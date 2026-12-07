"""Train and resume Shiyan 3D from prepared assets."""

from dataclasses import asdict
import json
import math

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .checkpoint import load_checkpoint, save_checkpoint
from .data import MODES, TrainingDataset, file_digest
from .model import MATERIAL_CHANNELS, ModelConfig, Shiyan3D, device_for


def make_loader(dataset, batch_size, workers, seed, shuffle):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        generator=torch.Generator().manual_seed(seed),
        shuffle=shuffle,
    )


def balanced_side_mean(values, positive, negative):
    counts = torch.stack((positive.sum(dim=1), negative.sum(dim=1)), dim=1)
    sums = torch.stack(
        ((values * positive).sum(dim=1), (values * negative).sum(dim=1)), dim=1
    )
    present = counts > 0
    return (sums / counts.clamp(min=1)).sum(dim=1) / present.sum(dim=1).clamp(min=1)


def anchor_occupancy_loss(sdf, occupied):
    logits = -sdf / 0.02
    target = occupied.to(dtype=sdf.dtype)
    probability = logits.sigmoid()
    intersection = (probability * target).sum(dim=1)
    union = probability.sum(dim=1) + target.sum(dim=1)
    dice_loss = 1 - (2 * intersection + 1) / (union + 1)
    classification = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    )
    return 0.02 * (classification.mean(dim=1) + dice_loss)


def shape_contrast_loss(sdf, occupied):
    # The paired fields are queried at the same XYZ points. Supervise only
    # locations where the two reference objects actually disagree.
    other_occupied = occupied.roll(1, dims=0)
    differs = occupied != other_occupied
    separation = (sdf.roll(1, dims=0) - sdf) * (2 * occupied.to(sdf.dtype) - 1)
    error = 0.02 * F.softplus((0.04 - separation) / 0.02)
    return (error * differs).sum(dim=1) / differs.sum(dim=1).clamp(min=1)


def ray_silhouette_loss(ray_sdf, foreground, view_present):
    logits = -ray_sdf.amin(dim=-1) / 0.02
    error = F.binary_cross_entropy_with_logits(
        logits, foreground.to(dtype=logits.dtype), reduction="none"
    )
    valid = view_present[:, :, None]
    return 0.02 * balanced_side_mean(
        error.flatten(1),
        (foreground & valid).flatten(1),
        (~foreground & valid).flatten(1),
    )


def batch_losses(
    model,
    batch,
    device,
    regularize_geometry=False,
    full_sdf_weight=0.0,
    surface_supervision=False,
    anchor_weight=0.0,
    silhouette_weight=0.0,
    view_shape_weight=0.0,
    camera_teacher_ratio=0.0,
    shape_contrast_weight=0.0,
):
    values = {
        key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)
    }
    condition = (
        values["images"],
        values["image_present"],
        values["tokens"],
        values["text_present"],
    )
    camera_options = {}
    if "view_cameras" in values and camera_teacher_ratio > 0 and model.training:
        camera_options = {
            "observed_cameras": values["view_cameras"],
            "camera_teacher_ratio": camera_teacher_ratio,
        }
    if view_shape_weight:
        planes, view_shape = model.encode(
            *condition, return_view_shape=True, **camera_options
        )
    else:
        planes = model.encode(*condition, **camera_options)
    sdf = model.sdf(planes, values["points"])
    material = model.material(planes, values["surface"])
    target = values["sdf"]
    # Weight near-surface accuracy without zeroing gradients for large initial errors.
    band = 0.10
    correction = sdf - target.clamp(-band, band)
    outside = torch.where(target >= 0, correction.clamp(max=0), correction.clamp(min=0))
    sdf_loss = torch.where(
        target.abs() <= band, (sdf - target).abs(), outside.abs()
    ).mean(dim=1)
    channel_losses = F.l1_loss(material, values["material"], reduction="none").mean(
        dim=1
    )
    material_loss = channel_losses.mean(dim=1)
    loss = sdf_loss + 0.5 * material_loss
    if surface_supervision:
        inside = target <= -0.002
        outside = target >= 0.002
        distance_error = (sdf - target.clamp(-band, band)).abs()
        balanced_distance = balanced_side_mean(distance_error, outside, inside)
        sign_error = 0.02 * F.softplus(-sdf * target.sign() / 0.02)
        balanced_sign = balanced_side_mean(sign_error, outside, inside)
        surface = model.sdf(planes, values["surface"][:, :1024])
        loss = balanced_distance + balanced_sign + 0.5 * surface.abs().mean(dim=1)
        loss = loss + 0.5 * material_loss
    if full_sdf_weight:
        # Keep absolute distance supervision outside the narrow surface band.
        distance_loss = F.smooth_l1_loss(sdf, target, beta=0.02, reduction="none")
        loss = loss + full_sdf_weight * distance_loss.mean(dim=1)
    if anchor_weight or shape_contrast_weight:
        anchor_sdf = model.sdf(planes, values["anchor_points"])
        if anchor_weight:
            loss = loss + anchor_weight * anchor_occupancy_loss(
                anchor_sdf, values["anchor_occupied"]
            )
        if shape_contrast_weight:
            loss = loss + shape_contrast_weight * shape_contrast_loss(
                anchor_sdf, values["anchor_occupied"]
            )
    if silhouette_weight:
        ray_points = values["silhouette_points"]
        ray_sdf = model.sdf(planes, ray_points.flatten(1, -2))
        loss = loss + silhouette_weight * ray_silhouette_loss(
            ray_sdf.reshape(ray_points.shape[:-1]),
            values["silhouette_foreground"],
            values["silhouette_present"],
        )
    if view_shape_weight:
        batch_size, views, points = view_shape.shape
        expected = values["anchor_occupied"][:, None].expand(-1, views, -1)
        view_loss = anchor_occupancy_loss(
            -0.02 * view_shape.reshape(-1, points), expected.reshape(-1, points)
        ).reshape(batch_size, views)
        present = values["image_present"]
        loss = loss + view_shape_weight * (
            (view_loss * present).sum(dim=1) / present.sum(dim=1).clamp(min=1)
        )
    if "view_cameras" in values:
        present = values["image_present"]
        camera_error = F.smooth_l1_loss(
            planes.predicted_cameras, values["view_cameras"], reduction="none"
        ).mean(dim=-1)
        loss = loss + 0.1 * (camera_error * present).sum(dim=-1) / present.sum(
            dim=-1
        ).clamp(min=1)
    if "view_depths" in values:
        target_depth = values["view_depths"]
        prediction, foreground_logit = planes.depth_maps.unbind(dim=2)
        foreground = target_depth > 0
        present = values["image_present"][:, :, None, None]
        present = present & (planes.depth_viewport.squeeze(2) > 0.5)
        positive = present & foreground
        negative = present & ~foreground
        mask_loss = F.binary_cross_entropy_with_logits(
            foreground_logit, foreground.to(foreground_logit.dtype), reduction="none"
        )
        depth_loss = F.smooth_l1_loss(
            prediction, target_depth, beta=0.05, reduction="none"
        )
        depth_loss = (depth_loss * positive).flatten(1).sum(dim=1) / positive.flatten(
            1
        ).sum(dim=1).clamp(min=1)
        loss = loss + 0.2 * (
            depth_loss
            + balanced_side_mean(
                mask_loss.flatten(1), positive.flatten(1), negative.flatten(1)
            )
        )
    if regularize_geometry:
        # Finite differences keep the local gradient loss differentiable through
        # grid_sample without relying on its unsupported second derivatives.
        count = min(128, target.shape[1])
        indices = target.abs().topk(count, dim=1, largest=False).indices
        center = values["points"].gather(1, indices[..., None].expand(-1, -1, 3))
        step = 0.01
        center = center.clamp(-1 + step, 1 - step)
        offset = torch.eye(3, dtype=center.dtype, device=center.device) * step
        neighbors = (
            center[:, :, None, :] + torch.cat((offset, -offset))[None, None, :, :]
        )
        distances = model.sdf(planes, neighbors.reshape(center.shape[0], -1, 3))
        positive, negative = distances.reshape(center.shape[0], count, 6).chunk(
            2, dim=-1
        )
        gradient = (positive - negative) / (2 * step)
        gradient_loss = (gradient.norm(dim=-1) - 1).abs().mean(dim=1)
        loss = loss + 0.02 * gradient_loss
        if not surface_supervision:
            # Ignore near-zero labels when supervising inside/outside.
            valid = target.abs() >= 0.002
            wrong_sign = F.softplus(-sdf * target.sign() / 0.02)
            sign_loss = (wrong_sign * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
            loss = loss + 0.03 * sign_loss
    return loss, sdf_loss, channel_losses


@torch.no_grad()
def evaluate(model, dataset, batch_size, workers, device, **geometry_options):
    model.eval()
    totals = {}
    for batch in make_loader(dataset, batch_size, workers, dataset.seed, shuffle=False):
        loss, sdf, channels = (
            value.cpu()
            for value in batch_losses(model, batch, device, **geometry_options)
        )
        for index, mode in enumerate(batch["mode"]):
            subtotal = totals.setdefault(
                mode,
                {
                    "count": 0,
                    "loss": 0.0,
                    "base_loss": 0.0,
                    "sdf": 0.0,
                    "material": [0.0] * len(MATERIAL_CHANNELS),
                },
            )
            subtotal["count"] += 1
            subtotal["loss"] += float(loss[index])
            subtotal["base_loss"] += float(sdf[index] + 0.5 * channels[index].mean())
            subtotal["sdf"] += float(sdf[index])
            subtotal["material"] = [
                left + right
                for left, right in zip(subtotal["material"], channels[index].tolist())
            ]
    for subtotal in totals.values():
        count = subtotal["count"]
        subtotal["loss"] /= count
        subtotal["base_loss"] /= count
        subtotal["sdf"] /= count
        subtotal["material"] = dict(
            zip(MATERIAL_CHANNELS, (value / count for value in subtotal["material"]))
        )
    return totals


def train_model(args):
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.workers < 0
        or args.seed < 0
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
        or not math.isfinite(args.full_sdf_weight)
        or args.full_sdf_weight < 0
        or not math.isfinite(args.anchor_weight)
        or args.anchor_weight < 0
        or not math.isfinite(args.shape_contrast_weight)
        or args.shape_contrast_weight < 0
        or (args.shape_contrast_weight and args.batch_size < 2)
        or not math.isfinite(args.silhouette_weight)
        or args.silhouette_weight < 0
        or not math.isfinite(args.view_shape_weight)
        or args.view_shape_weight < 0
        or (
            args.single_view_probability is not None
            and not 0 <= args.single_view_probability <= 1
        )
    ):
        raise ValueError(
            "invalid epochs, batch size, workers, seed, learning rate or SDF weight"
        )
    use_geometry_supervision = any(
        weight > 0
        for weight in (
            args.anchor_weight,
            args.shape_contrast_weight,
            args.silhouette_weight,
            args.view_shape_weight,
        )
    )
    if use_geometry_supervision != (args.geometry_anchors is not None):
        raise ValueError(
            "--geometry-anchors requires a positive geometry supervision weight"
        )
    checkpoint = load_checkpoint(args.resume) if args.resume else None
    if args.config and checkpoint:
        raise ValueError("a resumed run uses its saved model config")
    config = ModelConfig(
        **(
            checkpoint["config"]
            if checkpoint
            else json.loads(args.config.read_text(encoding="utf-8"))
            if args.config
            else {}
        )
    )
    if config.depth_conditioning != (args.depth_targets is not None):
        raise ValueError("depth conditioning requires matching --depth-targets")
    modes = MODES if args.mode == "all" else (args.mode,)
    training = TrainingDataset(
        args.dataset,
        "train",
        config,
        args.max_views,
        args.points,
        modes,
        args.seed,
        samples_per_asset=args.samples_per_asset,
        geometry_anchors=args.geometry_anchors,
        use_silhouettes=args.silhouette_weight > 0,
        single_view_probability=args.single_view_probability,
        depth_targets=args.depth_targets,
    )
    validation = TrainingDataset(
        args.dataset,
        "val",
        config,
        args.max_views,
        args.points,
        modes,
        args.seed + 1,
        geometry_anchors=args.geometry_anchors,
        use_silhouettes=args.silhouette_weight > 0,
        depth_targets=args.depth_targets,
    )
    if args.view_shape_weight and config.view_shape_points != len(
        training.anchor_points
    ):
        raise ValueError("view_shape_points must match the number of geometry anchors")
    if config.shape_lift_resolution:
        axis = torch.linspace(-1, 1, config.shape_lift_resolution)
        grid = torch.cartesian_prod(axis, axis, axis)
        if (
            not args.view_shape_weight
            or training.anchor_points.shape != grid.shape
            or not torch.allclose(grid, training.anchor_points, atol=1e-6)
        ):
            raise ValueError(
                "shape lift requires view shape supervision on its regular XYZ grid"
            )
    best_output = args.best_output
    if best_output:
        if not len(validation):
            raise ValueError("--best-output requires a nonempty validation split")
        if best_output.exists() or best_output.resolve() == args.output.resolve():
            raise ValueError("--best-output must be a new path distinct from --output")
    if not len(training):
        raise ValueError(
            "no training examples match the selected mode. Text input requires GLB captions"
        )
    trained_modes = sorted({mode for _, mode in training.records})
    if args.mode == "all" and "text" not in trained_modes:
        print(
            "No captions found in training assets. This run will train image-only conditioning.",
            flush=True,
        )
    settings = {
        "manifest_sha256": file_digest(args.dataset / "manifest.json"),
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_views": args.max_views,
        "single_view_probability": args.single_view_probability,
        "points": args.points,
        "modes": list(modes),
        "seed": args.seed,
        "samples_per_asset": args.samples_per_asset,
        "regularize_geometry": args.regularize_geometry,
        "full_sdf_weight": args.full_sdf_weight,
        "surface_supervision": args.surface_supervision,
        "anchor_weight": args.anchor_weight,
        "shape_contrast_weight": args.shape_contrast_weight,
        "silhouette_weight": args.silhouette_weight,
        "view_shape_weight": args.view_shape_weight,
        "geometry_anchors_sha256": file_digest(args.geometry_anchors)
        if args.geometry_anchors
        else None,
        "depth_targets_sha256": file_digest(args.depth_targets)
        if args.depth_targets
        else None,
    }
    if checkpoint and settings != {
        "samples_per_asset": 1,
        "regularize_geometry": False,
        "full_sdf_weight": 0.0,
        "surface_supervision": False,
        "anchor_weight": 0.0,
        "shape_contrast_weight": 0.0,
        "silhouette_weight": 0.0,
        "view_shape_weight": 0.0,
        "single_view_probability": None,
        "geometry_anchors_sha256": None,
        "depth_targets_sha256": None,
        **checkpoint["training_settings"],
    }:
        raise ValueError(
            "resuming requires matching data, sampling settings, learning rate and geometry loss"
        )
    device = device_for(args.device)
    torch.manual_seed(args.seed)
    model = Shiyan3D(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=0.01
    )
    start_epoch = 0
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"]
    if args.epochs <= start_epoch:
        raise ValueError(f"epochs must exceed the checkpoint epoch ({start_epoch})")
    if args.output.exists() and (
        not args.resume or args.output.resolve() != args.resume.resolve()
    ):
        raise ValueError(
            "output checkpoint already exists. Use --resume or a new output path"
        )

    print(
        json.dumps(
            {
                "parameters": sum(
                    parameter.numel() for parameter in model.parameters()
                ),
                "train_examples": len(training),
                "validation_examples": len(validation),
                "modes": trained_modes,
                "device": str(device),
            }
        ),
        flush=True,
    )
    geometry_options = {
        name: settings[name]
        for name in (
            "regularize_geometry",
            "full_sdf_weight",
            "surface_supervision",
            "anchor_weight",
            "shape_contrast_weight",
            "silhouette_weight",
            "view_shape_weight",
        )
    }
    best_loss = math.inf
    for epoch in range(start_epoch, args.epochs):
        if config.local_image_channels:
            geometry_options["camera_teacher_ratio"] = max(0.0, 1.0 - epoch / 12)
        training.epoch = epoch
        model.train()
        total = 0.0
        base_total = 0.0
        examples = 0
        for batch in make_loader(
            training, args.batch_size, args.workers, args.seed + epoch, shuffle=True
        ):
            optimizer.zero_grad(set_to_none=True)
            losses, sdf, channels = batch_losses(
                model, batch, device, **geometry_options
            )
            loss = losses.mean()
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"nonfinite loss at epoch {epoch + 1}, example {examples}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            total += float(loss.detach()) * len(losses)
            base_total += float(
                (sdf.detach() + 0.5 * channels.detach().mean(dim=1)).sum()
            )
            examples += len(losses)
        metrics = {
            "epoch": epoch + 1,
            "train_loss": total / examples,
            "train_base_loss": base_total / examples,
        }
        if len(validation):
            metrics["validation"] = evaluate(
                model,
                validation,
                args.batch_size,
                args.workers,
                device,
                **geometry_options,
            )
        state = {
            "config": asdict(config),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch + 1,
            "training_settings": settings,
            "trained_modes": trained_modes,
            "metrics": metrics,
        }
        save_checkpoint(args.output, state)
        if best_output:
            by_mode = metrics["validation"].values()
            validation_loss = sum(row["loss"] * row["count"] for row in by_mode)
            validation_loss /= sum(row["count"] for row in by_mode)
            if validation_loss < best_loss:
                save_checkpoint(best_output, state)
                best_loss = validation_loss
        print(json.dumps(metrics), flush=True)
