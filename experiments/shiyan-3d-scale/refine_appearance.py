"""Refine the color and PBR field independently of the shape decoder."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from photo_query_supervision import (
    photo_query_alignment_loss,
    photo_query_patch_albedo_loss,
)
from spatial_color_supervision import crossfit_spatial_color_target, spatial_color_loss
from shiyan.three_d.checkpoint import load_checkpoint, save_checkpoint
from shiyan.three_d.data import TrainingDataset, file_digest
from shiyan.three_d.model import ModelConfig, Shiyan3D
from shiyan.three_d.train import make_loader


def display_rgb(linear):
    return torch.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * linear.clamp_min(0.0031308).pow(1 / 2.4) - 0.055,
    )


def recolor_material_labels(batch, order, gain):
    for key in ("material", "near_material", "photo_albedo"):
        values = batch.get(key)
        if values is None:
            continue
        rgb = values[..., order]
        if key == "photo_albedo":
            # The paired pixel labels store sRGB, unlike the surface materials.
            rgb = torch.where(
                rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4)
            )
        rgb = (rgb * gain).clamp(0, 1)
        if key == "photo_albedo":
            rgb = display_rgb(rgb)
        batch[key] = torch.cat((rgb, values[..., 3:]), dim=-1)


class NearSurfaceDataset(TrainingDataset):
    def __init__(self, *args, near_targets, **kwargs):
        super().__init__(*args, **kwargs)
        with np.load(near_targets, allow_pickle=False) as data:
            if data["manifest_sha256"].item() != file_digest(
                self.path / "manifest.json"
            ):
                raise ValueError("material targets do not match the prepared dataset")
            digests = data["digests"].tolist()
            points, colors = data["points"], data["materials"]
        if (
            points.ndim != 3
            or points.shape[0] != len(digests)
            or points.shape[2] != 3
            or not points.shape[1]
            or colors.shape != (*points.shape[:2], 7)
            or len(set(digests)) != len(digests)
            or not np.isfinite(points).all()
            or not np.isfinite(colors).all()
            or (colors < 0).any()
            or (colors > 1).any()
        ):
            raise ValueError("invalid near-surface material targets")
        self.near_targets = dict(
            zip(digests, zip(points, colors, strict=True), strict=True)
        )
        if any(row["digest"] not in self.near_targets for row, _ in self.records):
            raise ValueError(
                "near-surface material targets are missing a prepared asset"
            )

    def __getitem__(self, index):
        batch = super().__getitem__(index)
        row, _ = self.records[index // self.samples_per_asset]
        points, colors = self.near_targets[row["digest"]]
        batch["near_surface"] = torch.from_numpy(points)
        batch["near_material"] = torch.from_numpy(colors)
        return batch


class MaterialPlaneTargets:
    def __init__(self, path, fixed, checkpoint):
        from prepare_material_plane_targets import VIEWS, validate_shard
        from shape_codec import fixed_training_view_indices

        spec = json.loads((path / "manifest.json").read_text())
        config = fixed.config
        expected = {
            "manifest_sha256": file_digest(fixed.path / "manifest.json"),
            "appearance_sha256": file_digest(checkpoint),
            "view_counts": list(VIEWS),
            "side": config.material_residual_side,
            "plane_channels": config.plane_channels,
            "fixed_photo_pool": fixed.manifest["views"],
            "count": len(fixed),
        }
        if any(spec.get(key) != value for key, value in expected.items()) or any(
            row["split"] != "train" for row, _ in fixed.records
        ):
            raise ValueError(
                "material plane targets require the matching training split and checkpoint"
            )
        self.varying_prefixes = VIEWS
        data = []
        start = 0
        for shard in spec["shards"]:
            stop = start + shard["assets"]
            file = path / f"targets-{start:04d}-{stop:04d}.npz"
            if (
                not start < stop <= len(fixed)
                or file.name != shard["file"]
                or file_digest(file) != shard["sha256"]
            ):
                raise ValueError(f"invalid material plane target shard {file}")
            indices = np.stack(
                [
                    fixed_training_view_indices(index, fixed.manifest["views"])
                    for index in range(start, stop)
                ]
            )
            validate_shard(
                file,
                [row["digest"] for row, _ in fixed.records[start:stop]],
                indices,
                config.plane_channels,
                config.material_residual_side,
            )
            with np.load(file, allow_pickle=False) as stored:
                data.append(stored["residual"])
            start = stop
        if start != len(fixed):
            raise ValueError(
                "material plane targets must cover the entire training split"
            )
        self.values = np.concatenate(data)
        self.scale = max(float(np.abs(self.values).mean(dtype=np.float64)), 1e-4)


class FixedAppearanceViews(Dataset):
    def __init__(
        self,
        training,
        counts=None,
        *,
        resample_supervision=False,
        rerender_path=None,
        plane_target_path=None,
        source_checkpoint=None,
        paired_relighting=False,
        base_color_cache=None,
        recolor_training=False,
        paired_base_color=False,
        mixed_view_epoch_offset=None,
    ):
        from shape_codec import fixed_training_dataset

        self.fixed = fixed_training_dataset(
            training, resample_supervision=resample_supervision
        )
        self.epoch = 0
        self.counts = counts or (1, 8, 2, 8, 3, 8, 4, 8, 5, 8, 6, 8, 7, 8)
        self.resample_supervision = resample_supervision
        self.rerenders = None
        self.base_color = None
        self.recolor_training = recolor_training
        self.paired_base_color = paired_base_color
        self.paired_relighting = paired_relighting
        self.mixed_view_epoch_offset = mixed_view_epoch_offset
        self.resampled = training if mixed_view_epoch_offset is not None else None
        self.plane_targets = (
            MaterialPlaneTargets(plane_target_path, self.fixed, source_checkpoint)
            if plane_target_path is not None
            else None
        )
        if rerender_path is not None:
            from fixed_view_rerenders import FixedViewRerenders

            self.rerenders = FixedViewRerenders(
                rerender_path,
                training.path / "manifest.json",
                training.records,
                training.config.image_size,
            )
        if base_color_cache is not None:
            from fixed_base_color_pairs import FixedBaseColorPairs

            self.base_color = FixedBaseColorPairs(
                base_color_cache,
                training.path / "manifest.json",
                training.records,
                training.config.image_size,
            )

    def __len__(self):
        return len(self.fixed)

    def __getitem__(self, index):
        if self.resample_supervision:
            self.fixed.epoch = self.epoch
        batch = self.fixed[index]
        cycle, slot = divmod(index + self.epoch, len(self.counts))
        if self.resampled is not None and cycle % 2:
            self.resampled.epoch = self.mixed_view_epoch_offset + self.epoch + 1
            sample = self.resampled[index]
            for key in (
                "images",
                "image_present",
                "view_cameras",
                "view_dimensions",
                "view_surface_maps",
                "photo_albedo",
            ):
                if key in sample:
                    batch[key] = sample[key]
        if self.base_color is not None:
            batch["geometry_images"] = batch["images"]
            if self.paired_base_color:
                batch["base_color_pair_present"] = bool(cycle % 2)
                batch["original_material"] = batch["material"]
                batch["base_color_order"] = torch.arange(3)
                batch["base_color_gain"] = torch.ones(3)
            if cycle % 2:
                from shape_codec import fixed_training_view_indices

                indices = fixed_training_view_indices(
                    index, self.fixed.manifest["views"]
                )
                original, changed, order, gain = self.base_color.load(index, indices)
                batch["geometry_images"] = original
                batch["images"] = changed if self.recolor_training else original
                if self.paired_base_color:
                    batch["base_color_order"] = order
                    batch["base_color_gain"] = gain
                if self.recolor_training:
                    recolor_material_labels(batch, order, gain)
        if self.rerenders is not None and (cycle % 2 or self.paired_relighting):
            from shape_codec import fixed_training_view_indices

            indices = fixed_training_view_indices(index, self.fixed.manifest["views"])
            rerendered = self.rerenders.images(index, indices)
            if self.paired_relighting:
                batch["relit_images"] = (
                    batch["images"].clone() if cycle % 2 else rerendered
                )
            if cycle % 2:
                batch["images"] = rerendered
        count = self.counts[slot]
        batch["images"][count:].zero_()
        batch["image_present"][count:] = False
        if self.base_color is not None:
            batch["geometry_images"][count:].zero_()
        if self.paired_relighting:
            batch["relit_images"][count:].zero_()
        if self.plane_targets is not None:
            prefixes = self.plane_targets.varying_prefixes
            batch["plane_target_present"] = count in prefixes
            # Keep a uniform batch shape. Unsupervised prefixes are masked in the loss.
            target = self.plane_targets.values[index, int(count == prefixes[-1])]
            batch["plane_target"] = torch.from_numpy(target)
        return batch


def local_color_pairs(points, colors):
    neighbors_count = min(5, points.shape[1])
    if neighbors_count < 2:
        raise ValueError("local color contrast needs at least two surface samples")
    pairs = []
    for xyz, rgb in zip(points.numpy(), colors.numpy(), strict=True):
        distance, neighbors = cKDTree(xyz).query(xyz, k=neighbors_count)
        distance, neighbors = distance[:, 1:], neighbors[:, 1:]
        valid = distance <= 0.08
        contrast = np.abs(rgb[:, None] - rgb[neighbors]).mean(axis=-1)
        selected = np.where(valid, contrast, -1).argmax(axis=1)
        pairs.append(
            np.column_stack(
                (neighbors[np.arange(len(xyz)), selected], valid.any(axis=1))
            )
        )
    return torch.from_numpy(np.stack(pairs))


def color_contrast_error(predicted, truth, pairs):
    index = pairs[..., :1].expand(-1, -1, predicted.shape[-1])
    predicted_contrast = predicted - predicted.gather(1, index)
    expected_contrast = truth - truth.gather(1, index)
    distance = (predicted_contrast - expected_contrast).abs().mean(dim=-1)
    valid = pairs[..., 1]
    return (distance * valid).sum() / valid.sum().clamp_min(1)


def surface_color_distribution_error(predicted, truth, points):
    """Compare lightness and signed chroma distributions within spatial octants."""
    center = (points.amin(dim=1, keepdim=True) + points.amax(dim=1, keepdim=True)) / 2
    octants = ((points >= center) * points.new_tensor((1, 2, 4))).sum(dim=-1)
    # The projections are in [-1, 1]. Offset intervals keep each octant disjoint.
    offsets = 3 * octants[..., None]
    directions = predicted.new_tensor(
        ((0.2126, 0.7152, 0.0722), (1, -1, 0), (0, 1, -1), (-1, 0, 1))
    )
    actual = (predicted @ directions.T + offsets).sort(dim=1).values
    expected = (truth @ directions.T + offsets).sort(dim=1).values
    return (actual - expected).abs().mean()


def material_loss(actual, truth, weights=None, *, color_weights=None):
    display_delta = (display_rgb(actual[..., :3]) - display_rgb(truth[..., :3])).abs()
    linear_delta = (actual[..., :3] - truth[..., :3]).abs()
    pbr_delta = (actual[..., 3:] - truth[..., 3:]).abs()
    display_error, linear_error, pbr_error = (
        delta.mean()
        if weights is None
        else (delta.mean(dim=-1) * weights).sum() / weights.sum().clamp_min(1)
        for delta in (display_delta, linear_delta, pbr_delta)
    )
    display_loss = display_error
    if color_weights is not None:
        total = color_weights.sum().clamp_min(1)
        display_loss = (display_delta.mean(dim=-1) * color_weights).sum() / total
        linear_error = (linear_delta.mean(dim=-1) * color_weights).sum() / total
    return 0.75 * display_loss + 0.25 * linear_error + 0.2 * pbr_error, display_error


def hard_color_weights(baseline, truth, supported, strength):
    """Focus on high-error base color while preserving each asset's weight."""
    error = (display_rgb(baseline) - display_rgb(truth)).abs().mean(dim=-1)
    difficulty = ((error * 255 - 16) / 48).clamp(0, 1)
    mask = supported.to(error.dtype)
    weighted = mask * (1 + strength * difficulty)
    count = mask.sum(dim=-1, keepdim=True).clamp_min(1)
    return weighted / (weighted.sum(dim=-1, keepdim=True) / count).clamp_min(1)


def surface_color_correspondence(points, projected, colors, supported, tolerance):
    """Keep near-surface RGB targets supported by nearby reference surface samples."""
    locations = projected.detach().cpu().numpy()
    support = supported.detach().cpu().numpy().astype(bool, copy=True)
    for xyz, projected_xyz, rgb, accepted in zip(
        points.detach().cpu().numpy(),
        locations,
        colors.detach().cpu().numpy(),
        support,
        strict=True,
    ):
        selected = np.flatnonzero(accepted)
        if len(selected):
            _, nearest = cKDTree(xyz).query(projected_xyz[selected])
            accepted[selected] = (
                np.abs(rgb[selected] - rgb[nearest]).mean(axis=1) <= tolerance
            )
    return torch.from_numpy(support).to(device=supported.device, dtype=supported.dtype)


def make_visible_albedo_head(channels):
    return nn.Sequential(
        nn.Conv2d(channels, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 3, 1)
    )


def visible_albedo_loss(head, maps, present, target):
    grid = round(target.shape[-2] ** 0.5)
    features = F.adaptive_avg_pool2d(maps[present], grid)
    predicted = head(features).sigmoid().flatten(2).transpose(1, 2)
    expected = target[present]
    weights = expected[..., 3]
    error = (predicted - expected[..., :3]).abs().mean(dim=-1)
    return (error * weights).sum() / weights.sum().clamp_min(1)


def visible_material_loss(model, field, maps, present, colors):
    xyz = maps[:, :, :3].permute(0, 1, 3, 4, 2).flatten(2, 3)
    visible = (maps[:, :, 3].flatten(2) > 0.5) & present[..., None]
    weights = colors[..., 3] * visible
    predicted = model.material(field, xyz.flatten(1, 2))[..., :3]
    expected = colors[..., :3].flatten(1, 2)
    error = (display_rgb(predicted) - expected).abs().mean(dim=-1)
    return (error * weights.flatten(1)).sum() / weights.sum().clamp_min(1)


def base_color_equivariance(predicted, original, order, gain):
    color = original[..., :3]
    indices = order[:, None].expand_as(color)
    transformed = (color.gather(-1, indices) * gain[:, None]).clamp(0, 1)
    return (display_rgb(predicted[..., :3]) - display_rgb(transformed)).abs().mean()


def appearance_loss(
    model,
    batch,
    device,
    surface_queries=None,
    albedo_head=None,
    albedo_weight=0.0,
    visible_weight=0.0,
    local_color_weight=0.0,
    plane_supervision=None,
    near_color_tolerance=0.0,
    paired_relighting_weight=0.0,
    base_color_equivariance_weight=0.0,
    hard_color_weight=0.0,
    spatial_rgb_residual_weight=0.0,
    photo_query_alignment_weight=0.0,
    photo_query_patch_albedo_weight=0.0,
    color_distribution_weight=0.0,
):
    images, present, tokens, text, points, truth = (
        batch[key].to(device)
        for key in (
            "images",
            "image_present",
            "tokens",
            "text_present",
            "surface",
            "material",
        )
    )
    field = model.encode(images, present, tokens, text)
    if photo_query_alignment_weight:
        actual, features = model.material_with_features(field, points)
        count = min(512, points.shape[1])
        query_features = features[:, :count]
        base_color = model.material_head(query_features)[..., :3]
        alignment = photo_query_alignment_loss(
            model.material_color_query,
            query_features,
            points[:, :count],
            base_color,
            field.material_color_memory,
            batch["view_surface_maps"].to(device),
            present,
        )
    else:
        actual = model.material(field, points)
    loss, display_error = material_loss(actual, truth)
    if color_distribution_weight:
        distribution = surface_color_distribution_error(
            display_rgb(actual[..., :3]), display_rgb(truth[..., :3]), points
        )
        loss = loss + color_distribution_weight * distribution
    if photo_query_alignment_weight:
        loss = loss + photo_query_alignment_weight * alignment
    if photo_query_patch_albedo_weight:
        patch_albedo = photo_query_patch_albedo_loss(
            field.material_color_memory, batch["photo_albedo"].to(device), present
        )
        loss = loss + photo_query_patch_albedo_weight * patch_albedo
    if "base_color_pair_present" in batch:
        paired = batch["base_color_pair_present"].nonzero(as_tuple=True)[0]
        if len(paired):
            original_images = batch["geometry_images"][paired].to(device)
            original_material = batch["original_material"][paired].to(device)
            order = batch["base_color_order"][paired].to(device)
            gain = batch["base_color_gain"][paired].to(device)
            paired = paired.to(device)
            original_field = model.encode(
                original_images, present[paired], tokens[paired], text[paired]
            )
            original = model.material(original_field, points[paired])
            original_loss, _ = material_loss(original, original_material)
            recolored = actual[paired]
            recolored_loss, _ = material_loss(recolored, truth[paired])
            paired_fraction = len(paired) / len(images)
            loss = loss + 0.5 * paired_fraction * (original_loss - recolored_loss)
            if base_color_equivariance_weight:
                consistency = base_color_equivariance(recolored, original, order, gain)
                loss = (
                    loss
                    + paired_fraction * base_color_equivariance_weight * consistency
                )
    if "relit_images" in batch:
        relit = model.encode(batch["relit_images"].to(device), present, tokens, text)
        relit_material = model.material(relit, points)
        relit_loss, relit_error = material_loss(relit_material, truth)
        consistency = (
            (display_rgb(actual[..., :3]) - display_rgb(relit_material[..., :3]))
            .abs()
            .mean()
        )
        loss = (loss + relit_loss) * 0.5 + paired_relighting_weight * consistency
        display_error = (display_error + relit_error) * 0.5
    local_error = None
    if local_color_weight:
        pairs = local_color_pairs(
            batch["surface"], display_rgb(batch["material"][..., :3])
        ).to(device)
        local_error = color_contrast_error(
            display_rgb(actual[..., :3]), display_rgb(truth[..., :3]), pairs
        )
        loss = loss + local_color_weight * local_error
    near_error = None
    if "near_surface" in batch:
        nearby = model.material(field, batch["near_surface"].to(device))
        near_loss, near_error = material_loss(nearby, batch["near_material"].to(device))
        loss = loss + 0.5 * near_loss
    elif surface_queries is not None:
        geometry_images = batch.get("geometry_images")
        if geometry_images is not None:
            geometry_images = geometry_images.to(device)
        else:
            geometry_images = images
        projected, weights = surface_queries(geometry_images, present, points)
        if spatial_rgb_residual_weight:
            nearby, features = model.material_with_features(field, projected)
            with torch.no_grad():
                base_rgb = display_rgb(model.material_head(features)[..., :3].sigmoid())
                target, valid = crossfit_spatial_color_target(
                    projected, base_rgb, display_rgb(truth[..., :3]), weights
                )
            loss = loss + spatial_rgb_residual_weight * spatial_color_loss(
                display_rgb(nearby[..., :3]), target, valid
            )
        else:
            nearby = model.material(field, projected)
        color_weights = None
        if near_color_tolerance:
            color_weights = surface_color_correspondence(
                batch["surface"],
                projected,
                display_rgb(batch["material"][..., :3]),
                weights,
                near_color_tolerance,
            )
        if hard_color_weight:
            with torch.no_grad():
                # The original feature and material layers are frozen in residual training.
                features = model.field_features(field, projected)
                baseline = model.material_head(features)[..., :3].sigmoid()
                supported = weights if color_weights is None else color_weights
                color_weights = hard_color_weights(
                    baseline, truth[..., :3], supported, hard_color_weight
                )
        near_loss, near_error = material_loss(
            nearby, truth, weights, color_weights=color_weights
        )
        loss = loss + 0.5 * near_loss
    if model.config.local_image_channels:
        camera_error = F.smooth_l1_loss(
            field.predicted_cameras, batch["view_cameras"].to(device), reduction="none"
        ).mean(dim=-1)
        loss = loss + 0.1 * (camera_error * present).sum() / present.sum()
    albedo_error = None
    visible_error = None
    if albedo_head is not None:
        colors = batch["photo_albedo"].to(device)
        albedo_error = visible_albedo_loss(albedo_head, field.maps, present, colors)
        loss = loss + albedo_weight * albedo_error
        if visible_weight:
            visible_error = visible_material_loss(
                model, field, batch["view_surface_maps"].to(device), present, colors
            )
            loss = loss + visible_weight * visible_error
    plane_error = None
    if plane_supervision is not None:
        weight, scale = plane_supervision
        adjustment = model.material_plane_adjustment(field)
        target = batch["plane_target"].to(device=device, dtype=adjustment.dtype)
        valid = batch["plane_target_present"].to(device)
        distance = F.smooth_l1_loss(
            adjustment / scale, target / scale, reduction="none"
        )
        plane_error = (
            distance.flatten(1).mean(dim=1) * valid
        ).sum() / valid.sum().clamp_min(1)
        loss = loss + weight * plane_error
    return (
        loss,
        display_error,
        near_error,
        albedo_error,
        visible_error,
        local_error,
        plane_error,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--from-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--near-targets", type=Path)
    parser.add_argument("--surface-geometry", type=Path)
    parser.add_argument("--surface-points", type=int, default=4096)
    parser.add_argument("--photo-albedo-targets", type=Path)
    parser.add_argument("--photo-albedo-weight", type=float, default=0.35)
    parser.add_argument("--visible-material-weight", type=float, default=0.0)
    parser.add_argument("--local-color-weight", type=float, default=0.0)
    parser.add_argument("--color-distribution-weight", type=float, default=0.0)
    parser.add_argument("--near-color-tolerance", type=float, default=0.0)
    parser.add_argument("--hard-color-weight", type=float, default=0.0)
    parser.add_argument("--spatial-rgb-residual-weight", type=float, default=0.0)
    parser.add_argument("--material-residual-side", type=int)
    parser.add_argument("--material-rgb-residual-width", type=int)
    parser.add_argument("--material-query-photo-width", type=int)
    parser.add_argument("--material-query-patch-side", type=int, choices=(8, 16))
    parser.add_argument("--photo-query-surface-maps", type=Path)
    parser.add_argument("--photo-query-alignment-weight", type=float, default=0.0)
    parser.add_argument("--photo-query-patch-albedo-targets", type=Path)
    parser.add_argument("--photo-query-patch-albedo-weight", type=float, default=0.0)
    parser.add_argument("--material-photo-read", action="store_true")
    parser.add_argument("--material-plane-targets", type=Path)
    parser.add_argument("--material-plane-weight", type=float, default=0.05)
    parser.add_argument("--single-view-only", action="store_true")
    parser.add_argument("--fixed-training-views", action="store_true")
    parser.add_argument("--mixed-view-epoch-offset", type=int)
    parser.add_argument("--fixed-appearance-cache", type=Path)
    parser.add_argument("--base-color-cache", type=Path)
    parser.add_argument("--recolor-training", action="store_true")
    parser.add_argument("--base-color-equivariance-weight", type=float)
    parser.add_argument("--paired-relighting-weight", type=float)
    args = parser.parse_args()
    if (
        not np.isfinite(args.color_distribution_weight)
        or args.color_distribution_weight < 0
        or (args.color_distribution_weight and args.surface_points < 2)
    ):
        parser.error(
            "color distribution supervision needs a nonnegative weight and at least two surface samples"
        )
    if (
        args.output.exists()
        or min(args.epochs, args.batch_size, args.surface_points) < 1
        or not np.isfinite(args.photo_albedo_weight)
        or args.photo_albedo_weight <= 0
        or not np.isfinite(args.visible_material_weight)
        or args.visible_material_weight < 0
    ):
        parser.error("use a new output path and positive epoch and batch counts")
    if args.surface_geometry and args.near_targets:
        parser.error(
            "select either cached query targets or reconstructed surface targets"
        )
    residual_training = (
        args.material_residual_side is not None
        or args.material_rgb_residual_width is not None
    )
    if (
        not np.isfinite(args.hard_color_weight)
        or args.hard_color_weight < 0
        or (
            args.hard_color_weight
            and (args.surface_geometry is None or not residual_training)
        )
    ):
        parser.error(
            "--hard-color-weight requires a finite nonnegative weight, reconstructed "
            "surfaces, and a material residual with frozen base weights"
        )
    if (
        not np.isfinite(args.spatial_rgb_residual_weight)
        or args.spatial_rgb_residual_weight < 0
        or (
            args.spatial_rgb_residual_weight
            and (
                args.surface_geometry is None
                or args.material_rgb_residual_width is None
                or args.surface_points < 2
            )
        )
    ):
        parser.error(
            "spatial RGB supervision requires reconstructed surfaces, "
            "a trainable RGB residual, and at least two surface samples"
        )
    if (
        args.material_query_patch_side is not None
        and args.material_query_photo_width is None
    ):
        parser.error("a material query patch grid requires a trainable photo query")
    if args.material_query_photo_width is not None and (
        args.material_query_photo_width < 1 or args.material_rgb_residual_width is None
    ):
        parser.error("material photo queries require the RGB residual training option")
    if (
        not np.isfinite(args.photo_query_alignment_weight)
        or args.photo_query_alignment_weight < 0
        or bool(args.photo_query_alignment_weight)
        != bool(args.photo_query_surface_maps)
        or (
            args.photo_query_alignment_weight
            and (
                args.material_query_photo_width is None
                or args.visible_material_weight
                or args.near_targets is not None
            )
        )
    ):
        parser.error(
            "photo query alignment needs its own visible XYZ maps and a trainable query"
        )
    if (
        not np.isfinite(args.photo_query_patch_albedo_weight)
        or args.photo_query_patch_albedo_weight < 0
        or bool(args.photo_query_patch_albedo_weight)
        != bool(args.photo_query_patch_albedo_targets)
        or (
            args.photo_query_patch_albedo_weight
            and (args.material_query_photo_width is None or args.photo_albedo_targets)
        )
    ):
        parser.error(
            "patch albedo requires its own color targets and a trainable photo query"
        )
    if args.photo_query_patch_albedo_targets:
        with np.load(
            args.photo_query_patch_albedo_targets, allow_pickle=False
        ) as archive:
            if not (
                archive["paired_visible_rays"].item() and archive["train_only"].item()
            ):
                parser.error("patch albedo requires paired, training-only color labels")
            albedo_side = archive["patch_grid"].item()
    if not 0 <= args.near_color_tolerance <= 1 or (
        args.near_color_tolerance and not args.surface_geometry
    ):
        parser.error(
            "near-color tolerance must be in [0, 1] and requires reconstructed surfaces"
        )
    if args.fixed_training_views and args.single_view_only:
        parser.error("fixed training uses the 1–8 view prefixes")
    if args.mixed_view_epoch_offset is not None and (
        args.mixed_view_epoch_offset < 0
        or not args.fixed_training_views
        or args.fixed_appearance_cache is not None
        or args.base_color_cache is not None
        or args.material_plane_targets is not None
    ):
        parser.error(
            "mixed views require fixed prefixes without a fixed-photo alternate cache"
        )
    if args.fixed_appearance_cache is not None and not args.fixed_training_views:
        parser.error("--fixed-appearance-cache requires --fixed-training-views")
    if args.recolor_training and args.base_color_cache is None:
        parser.error("--recolor-training requires --base-color-cache")
    if args.base_color_equivariance_weight is not None and (
        not args.recolor_training
        or not np.isfinite(args.base_color_equivariance_weight)
        or args.base_color_equivariance_weight < 0
    ):
        parser.error(
            "base color equivariance requires paired recoloring and a nonnegative weight"
        )
    if args.base_color_cache is not None and (
        not args.fixed_training_views
        or args.fixed_appearance_cache is not None
        or args.material_plane_targets is not None
    ):
        parser.error(
            "base color pairs require fixed views and one alternate photo cache"
        )
    if args.paired_relighting_weight is not None and (
        not np.isfinite(args.paired_relighting_weight)
        or args.paired_relighting_weight < 0
        or args.fixed_appearance_cache is None
        or args.material_residual_side is None
    ):
        parser.error(
            "paired relighting requires a fixed rerender cache and a material residual"
        )
    if args.material_photo_read and args.material_residual_side is None:
        parser.error("--material-photo-read requires --material-residual-side")
    if args.material_plane_targets is not None and (
        not args.fixed_training_views
        or args.material_residual_side is None
        or args.fixed_appearance_cache is not None
        or not np.isfinite(args.material_plane_weight)
        or args.material_plane_weight <= 0
    ):
        parser.error(
            "material plane targets require fixed photos, a residual adapter, and a positive weight"
        )
    if (
        not np.isfinite(args.local_color_weight)
        or args.local_color_weight < 0
        or (args.local_color_weight and args.surface_points < 2)
    ):
        parser.error(
            "--local-color-weight requires a nonnegative weight and at least two surface points"
        )
    if args.visible_material_weight:
        if not args.photo_albedo_targets:
            parser.error("--visible-material-weight requires paired ray targets")
        with np.load(args.photo_albedo_targets, allow_pickle=False) as data:
            if (
                "paired_visible_rays" not in data
                or not data["paired_visible_rays"].item()
            ):
                parser.error(
                    "use targets generated from paired XYZ and base-color rays"
                )
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = load_checkpoint(args.from_checkpoint)
    cfg = ModelConfig(**source["config"])
    new_modules = set()
    if args.material_residual_side is not None:
        side = args.material_residual_side
        if not 1 <= side <= cfg.plane_size or cfg.material_residual_side not in (
            0,
            side,
        ):
            parser.error(
                "material residual side must match an existing adapter or fit the base plane"
            )
        if cfg.material_residual_side == 0:
            new_modules.add("material_plane_residual")
        cfg = replace(cfg, material_residual_side=side)
    if args.material_photo_read and not cfg.material_photo_read:
        new_modules.add("material_photo_reader")
        cfg = replace(cfg, material_photo_read=True)
    if args.material_rgb_residual_width is not None:
        width = args.material_rgb_residual_width
        if width < 1 or cfg.material_rgb_residual_width not in (0, width):
            parser.error(
                "RGB residual width must be positive and match a loaded adapter"
            )
        if not cfg.material_rgb_residual_width:
            new_modules.add("material_rgb_residual")
        cfg = replace(cfg, material_rgb_residual_width=width)
    if args.material_query_photo_width is not None:
        width = args.material_query_photo_width
        if (
            cfg.material_query_photo_width not in (0, width)
            or not cfg.local_image_channels
        ):
            parser.error(
                "photo-query width must match a loaded adapter and use local image features"
            )
        if not cfg.material_query_photo_width:
            new_modules.add("material_color_query")
        if (
            args.photo_query_patch_albedo_weight
            and not cfg.material_query_patch_albedo
            and "material_color_query" not in new_modules
        ):
            new_modules.update(
                ("material_color_query.patch_albedo", "material_color_query.albedo_mix")
            )
        patch_side = args.material_query_patch_side or cfg.material_query_patch_side
        if args.photo_query_patch_albedo_targets and albedo_side != patch_side:
            parser.error("patch albedo labels must match the material query grid")
        cfg = replace(
            cfg,
            material_query_photo_width=width,
            material_query_patch_side=patch_side,
            material_query_patch_albedo=bool(args.photo_query_patch_albedo_weight)
            or cfg.material_query_patch_albedo,
        )
    model = Shiyan3D(cfg).to(device)
    incompatible = model.load_state_dict(source["model"], strict=not new_modules)
    if new_modules:
        expected = {
            f"{name}.{key}"
            for name in new_modules
            for key in model.get_submodule(name).state_dict()
        }
        if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
            raise ValueError(
                "the starting material checkpoint differs beyond the new residual"
            )
    albedo_head = None
    params = list(model.parameters())
    trainable_residuals = []
    if args.material_residual_side is not None:
        trainable_residuals.append(model.material_plane_residual)
        if model.material_photo_reader is not None:
            trainable_residuals.append(model.material_photo_reader)
    if args.material_rgb_residual_width is not None:
        trainable_residuals.append(model.material_rgb_residual)
    if args.material_query_photo_width is not None:
        trainable_residuals.append(model.material_color_query)
    if residual_training:
        model.requires_grad_(False)
        params = [
            param
            for residual in trainable_residuals
            for param in residual.requires_grad_(True).parameters()
        ]
    if args.photo_albedo_targets:
        if not cfg.local_image_channels:
            parser.error("photo albedo supervision requires local image features")
        with torch.random.fork_rng(devices=[]):
            albedo_head = make_visible_albedo_head(cfg.local_image_channels).to(device)
        if source.get("photo_albedo_head") is not None:
            albedo_head.load_state_dict(source["photo_albedo_head"])
        params.extend(albedo_head.parameters())
    del source
    surface_queries = None
    if args.surface_geometry:
        from material_surface_queries import MaterialSurfaceQueries

        surface_queries = MaterialSurfaceQueries(args.surface_geometry, device)
    optimizer = torch.optim.AdamW(params, lr=0.0003 if residual_training else 0.0001)
    dataset = NearSurfaceDataset if args.near_targets else TrainingDataset
    target_args = {"near_targets": args.near_targets} if args.near_targets else {}
    if args.photo_albedo_targets:
        target_args["photo_albedo_targets"] = args.photo_albedo_targets
    if args.visible_material_weight:
        target_args["surface_map_targets"] = args.photo_albedo_targets
    validation_cycle = (1,) if args.single_view_only else ()
    training_cycle = (8,) if args.fixed_training_views else validation_cycle
    training, validation = [
        dataset(
            args.dataset,
            split,
            cfg,
            1 if args.single_view_only else 8,
            args.surface_points,
            ("image",),
            seed,
            single_view_probability=None if cycle else 0.5,
            view_count_cycle=cycle,
            **target_args,
            **(
                {"surface_map_targets": args.photo_query_surface_maps}
                if split == "train" and args.photo_query_alignment_weight
                else {}
            ),
            **(
                {"photo_albedo_targets": args.photo_query_patch_albedo_targets}
                if split == "train" and args.photo_query_patch_albedo_weight
                else {}
            ),
        )
        for split, seed, cycle in (
            ("train", 42, training_cycle),
            ("val", 43, validation_cycle),
        )
    ]
    if args.fixed_training_views:
        training = FixedAppearanceViews(
            training,
            rerender_path=args.fixed_appearance_cache,
            plane_target_path=args.material_plane_targets,
            source_checkpoint=args.from_checkpoint,
            paired_relighting=args.paired_relighting_weight is not None,
            base_color_cache=args.base_color_cache,
            recolor_training=args.recolor_training,
            paired_base_color=args.base_color_equivariance_weight is not None,
            mixed_view_epoch_offset=args.mixed_view_epoch_offset,
        )
    plane_supervision = (
        (args.material_plane_weight, training.plane_targets.scale)
        if args.material_plane_targets is not None
        else None
    )
    rerender_manifest = (
        file_digest(args.fixed_appearance_cache / "manifest.json")
        if args.fixed_appearance_cache is not None
        else None
    )
    base_color_manifest = (
        file_digest(args.base_color_cache / "manifest.json")
        if args.base_color_cache is not None
        else None
    )
    best = float("inf")
    for epoch in range(args.epochs):
        training.epoch = epoch
        model.train()
        if residual_training:
            model.eval()
            for residual in trainable_residuals:
                residual.train()
        train_error = train_near_error = train_albedo_error = train_visible_error = 0.0
        train_local_error = 0.0
        train_plane_error = train_plane_count = 0.0
        for batch in make_loader(
            training, args.batch_size, args.workers, 42 + epoch, True
        ):
            optimizer.zero_grad(set_to_none=True)
            (
                loss,
                display_error,
                near_error,
                albedo_error,
                visible_error,
                local_error,
                plane_error,
            ) = appearance_loss(
                model,
                batch,
                device,
                surface_queries,
                albedo_head,
                args.photo_albedo_weight,
                args.visible_material_weight,
                args.local_color_weight,
                plane_supervision,
                args.near_color_tolerance,
                args.paired_relighting_weight or 0.0,
                args.base_color_equivariance_weight or 0.0,
                hard_color_weight=args.hard_color_weight,
                spatial_rgb_residual_weight=args.spatial_rgb_residual_weight,
                photo_query_alignment_weight=args.photo_query_alignment_weight,
                photo_query_patch_albedo_weight=args.photo_query_patch_albedo_weight,
                color_distribution_weight=args.color_distribution_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            train_error += float(display_error.detach()) * len(batch["images"])
            if near_error is not None:
                train_near_error += float(near_error.detach()) * len(batch["images"])
            if albedo_error is not None:
                train_albedo_error += float(albedo_error.detach()) * len(
                    batch["images"]
                )
            if visible_error is not None:
                train_visible_error += float(visible_error.detach()) * len(
                    batch["images"]
                )
            if local_error is not None:
                train_local_error += float(local_error.detach()) * len(batch["images"])
            if plane_error is not None:
                plane_count = int(batch["plane_target_present"].sum())
                train_plane_count += plane_count
                train_plane_error += float(plane_error.detach()) * plane_count
        model.eval()
        dev_error = dev_near_error = dev_albedo_error = dev_visible_error = 0.0
        dev_local_error = 0.0
        with torch.no_grad():
            for batch in make_loader(
                validation, args.batch_size, args.workers, 43, False
            ):
                (
                    _,
                    display_error,
                    near_error,
                    albedo_error,
                    visible_error,
                    local_error,
                    _,
                ) = appearance_loss(
                    model,
                    batch,
                    device,
                    surface_queries,
                    albedo_head,
                    args.photo_albedo_weight,
                    args.visible_material_weight,
                    args.local_color_weight,
                )
                dev_error += float(display_error) * len(batch["images"])
                if near_error is not None:
                    dev_near_error += float(near_error) * len(batch["images"])
                if albedo_error is not None:
                    dev_albedo_error += float(albedo_error) * len(batch["images"])
                if visible_error is not None:
                    dev_visible_error += float(visible_error) * len(batch["images"])
                if local_error is not None:
                    dev_local_error += float(local_error) * len(batch["images"])
        row = {
            "epoch": epoch + 1,
            "train_srgb_mae_255": 255 * train_error / len(training),
            "dev_srgb_mae_255": 255 * dev_error / len(validation),
        }
        if albedo_head is not None:
            row["train_photo_albedo_mae_255"] = 255 * train_albedo_error / len(training)
            row["dev_photo_albedo_mae_255"] = 255 * dev_albedo_error / len(validation)
        if args.visible_material_weight:
            row["train_visible_material_mae_255"] = (
                255 * train_visible_error / len(training)
            )
            row["dev_visible_material_mae_255"] = (
                255 * dev_visible_error / len(validation)
            )
        if args.local_color_weight:
            row["train_local_color_contrast_mae_255"] = (
                255 * train_local_error / len(training)
            )
            row["dev_local_color_contrast_mae_255"] = (
                255 * dev_local_error / len(validation)
            )
        if plane_supervision is not None:
            row["train_plane_huber"] = train_plane_error / train_plane_count
            row["train_plane_supervised_sample_count"] = int(train_plane_count)
        selection = row["dev_srgb_mae_255"]
        if args.fixed_training_views:
            selection = row["train_srgb_mae_255"]
        if args.near_targets or args.surface_geometry:
            row["train_near_srgb_mae_255"] = 255 * train_near_error / len(training)
            row["dev_near_srgb_mae_255"] = 255 * dev_near_error / len(validation)
            selection = row["train_srgb_mae_255"] + 0.5 * row["train_near_srgb_mae_255"]
        if args.visible_material_weight:
            selection += (
                args.visible_material_weight * row["train_visible_material_mae_255"]
            )
        is_selected = (
            selection < best
            if base_color_manifest is None
            else epoch + 1 == args.epochs
        )
        if is_selected:
            best = selection
            save_checkpoint(
                args.output,
                {
                    "config": asdict(cfg),
                    "model": model.state_dict(),
                    "epoch": epoch + 1,
                    "trained_modes": ["image"],
                    "fixed_appearance_views": args.fixed_training_views,
                    "mixed_view_epoch_offset": args.mixed_view_epoch_offset,
                    "fixed_appearance_manifest_sha256": rerender_manifest,
                    "base_color_manifest_sha256": base_color_manifest,
                    "recolor_training": args.recolor_training,
                    "base_color_equivariance_weight": args.base_color_equivariance_weight,
                    "paired_relighting_weight": args.paired_relighting_weight,
                    "starting_checkpoint": str(args.from_checkpoint),
                    "material_surface_geometry": str(args.surface_geometry)
                    if args.surface_geometry
                    else None,
                    "photo_albedo_head": albedo_head.state_dict()
                    if albedo_head is not None
                    else None,
                    "visible_material_weight": args.visible_material_weight,
                    "local_color_weight": args.local_color_weight,
                    "color_distribution_weight": args.color_distribution_weight,
                    "near_color_tolerance": args.near_color_tolerance,
                    "hard_color_weight": args.hard_color_weight,
                    "spatial_rgb_residual_weight": args.spatial_rgb_residual_weight,
                    "photo_query_alignment_weight": args.photo_query_alignment_weight,
                    "photo_query_patch_albedo_weight": args.photo_query_patch_albedo_weight,
                    "material_plane_targets_sha256": file_digest(
                        args.material_plane_targets / "manifest.json"
                    )
                    if plane_supervision is not None
                    else None,
                    "material_plane_weight": args.material_plane_weight
                    if plane_supervision is not None
                    else None,
                    "single_view_only": args.single_view_only,
                    "metrics": row,
                },
            )
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
