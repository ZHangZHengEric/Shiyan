"""Learn a color residual from foreground image statistics and an existing PBR field."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from material_surface_queries import MaterialSurfaceQueries
from object_frame import uniform_background_foreground
from refine_appearance import (
    FixedAppearanceViews,
    NearSurfaceDataset,
    color_contrast_error,
    display_rgb,
    local_color_pairs,
)
from shiyan.three_d.checkpoint import load_checkpoint, save_checkpoint
from shiyan.three_d.data import TrainingDataset, file_digest
from shiyan.three_d.model import ModelConfig, Shiyan3D
from shiyan.three_d.train import make_loader


def observed_color(images, present, palette_bins=0, patch_grid=0):
    rgb = images.flatten(0, 1)
    mask, reliable = uniform_background_foreground(rgb)
    rgb = (rgb + 1) * 0.5
    area = mask.sum((1, 2)).clamp_min(1)[:, None]
    mask = mask[:, None]
    mean = (rgb * mask).sum((2, 3)) / area
    square = (rgb.square() * mask).sum((2, 3)) / area
    weights = (reliable.reshape_as(present) & present)[..., None]
    count = weights.sum(1).clamp_min(1)
    mean = (mean.reshape(*present.shape, 3) * weights).sum(1) / count
    square = (square.reshape(*present.shape, 3) * weights).sum(1) / count
    coverage = weights.sum(1) / present.sum(1, keepdim=True).clamp_min(1)
    stats = [mean, (square - mean.square()).clamp_min(0).sqrt()]
    if palette_bins:
        # Keep joint colors: red and blue patches must not become a
        # single purple observation after averaging across the foreground.
        bins = (rgb.clamp(0, 1) * palette_bins).long().clamp(max=palette_bins - 1)
        palette = (bins[:, 0] * palette_bins + bins[:, 1]) * palette_bins + bins[:, 2]
        histogram = rgb.new_zeros(len(rgb), palette_bins**3)
        histogram.scatter_add_(1, palette.flatten(1), mask.flatten(1).to(rgb.dtype))
        histogram = (histogram / area).reshape(*present.shape, -1)
        stats.append((histogram * weights).sum(1) / count)
    if patch_grid:
        stats.append(color_patches(rgb, mask, weights, patch_grid))
    return torch.cat((*stats, coverage), -1)


def color_patches(rgb, mask, reliable, side):
    size = (side, side)
    coverage = F.adaptive_avg_pool2d(mask.to(rgb.dtype), size)
    denominator = coverage.clamp_min(1e-6)
    average = F.adaptive_avg_pool2d(rgb * mask, size) / denominator
    square = F.adaptive_avg_pool2d(rgb.square() * mask, size) / denominator
    spread = (square - average.square()).clamp_min(0).sqrt()
    axis = (torch.arange(side, device=rgb.device, dtype=rgb.dtype) + 0.5) * (
        2 / side
    ) - 1
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    position = torch.stack((x, y)).expand(len(rgb), -1, -1, -1)
    tokens = torch.cat((average, spread, position, coverage), dim=1)
    tokens = tokens.flatten(2).transpose(1, 2)
    batch, views = reliable.shape[:2]
    return (tokens.reshape(batch, views, side**2, 9) * reliable[..., None]).flatten(1)


class ColorPatchResidual(nn.Module):
    def __init__(self, channels, spatial_context=False, patch_albedo=False):
        super().__init__()
        self.query = nn.Linear(channels, 24)
        self.keys = nn.Linear(9, 24)
        self.values = nn.Linear(9, 24)
        self.delta = nn.Sequential(
            nn.Linear(channels + 24, 48), nn.GELU(), nn.Linear(48, 3)
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.context_query = nn.Linear(16, 24, bias=False) if spatial_context else None
        self.context_delta = nn.Linear(16, 48, bias=False) if spatial_context else None
        self.delight = (
            nn.Sequential(nn.Linear(9, 48), nn.GELU(), nn.Linear(48, 3))
            if patch_albedo
            else None
        )
        if spatial_context:
            nn.init.zeros_(self.context_query.weight)
            nn.init.zeros_(self.context_delta.weight)
        if self.delight is not None:
            nn.init.zeros_(self.delight[-1].weight)
            nn.init.zeros_(self.delight[-1].bias)

    def unlit(self, patches):
        return (patches[..., :3] + self.delight(patches)).clamp(0, 1)

    def forward(self, points, patches, context=None):
        coverage = patches[..., -1]
        if self.delight is not None:
            patches = torch.cat((self.unlit(patches), patches[..., 3:]), dim=-1)
        bias = coverage.clamp_min(1e-6).log().masked_fill(coverage <= 0, -torch.inf)
        # Always provide a zero-valued fallback token.
        keys = F.pad(self.keys(patches), (0, 0, 0, 1))
        values = F.pad(self.values(patches), (0, 0, 0, 1))
        bias = F.pad(bias, (0, 1), value=-4)
        query = self.query(points)
        if self.context_query is not None:
            context = context.to(query.dtype)
            query = query + self.context_query(context)
        local = F.scaled_dot_product_attention(
            query[:, None],
            keys[:, None],
            values[:, None],
            bias[:, None, None],
        )[:, 0]
        values = torch.cat((points, local), dim=-1)
        if self.context_delta is None:
            return self.delta(values)
        hidden = self.delta[0](values) + self.context_delta(context)
        return self.delta[2](self.delta[1](hidden))


class ColorCalibration(nn.Module):
    def __init__(
        self,
        palette_bins=0,
        patch_grid=0,
        spatial_context=False,
        patch_albedo=False,
        pbr_residual=False,
        affine_color=False,
    ):
        super().__init__()
        self.palette_bins = palette_bins
        self.patch_grid = patch_grid
        self.spatial_context = spatial_context
        self.patch_albedo = patch_albedo
        self.affine_color = None
        if affine_color:
            self.affine_color = nn.Linear(7 + palette_bins**3, 12)
            nn.init.zeros_(self.affine_color.weight)
            nn.init.zeros_(self.affine_color.bias)
        self.residual = nn.Sequential(
            nn.Linear(17 + palette_bins**3, 64), nn.GELU(), nn.Linear(64, 3)
        )
        self.patch_residual = (
            ColorPatchResidual(17, spatial_context, patch_albedo)
            if patch_grid
            else None
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.pbr_residual = None
        if pbr_residual:
            self.pbr_residual = nn.Sequential(
                nn.Linear(17 + palette_bins**3, 48), nn.GELU(), nn.Linear(48, 2)
            )
            nn.init.zeros_(self.pbr_residual[-1].weight)
            nn.init.zeros_(self.pbr_residual[-1].bias)

    @classmethod
    def from_checkpoint(cls, state):
        calibration = cls(
            state.get("palette_bins", 0),
            state.get("patch_grid", 0),
            state.get("spatial_context", False),
            state.get("patch_albedo", False),
            state.get("pbr_residual", False),
            state.get("affine_color", False),
        )
        calibration.load_state_dict(state["model"])
        return calibration

    def patches(self, observed):
        return observed[:, 6 + self.palette_bins**3 : -1].reshape(len(observed), -1, 9)

    def albedo_error(self, observed, target):
        patches = self.patches(observed)
        target = target.flatten(1, 2)
        weight = target[..., -1:] * (patches[..., -1:] > 0)
        error = (self.patch_residual.unlit(patches) - target[..., :3]).abs()
        return (error * weight).sum() / (3 * weight.sum()).clamp_min(1)

    def rgb(self, material, points, observed, context=None):
        color = display_rgb(material[..., :3])
        condition = observed[:, None].expand(-1, points.shape[1], -1)
        point_values = torch.cat((color, material[..., 3:], points), dim=-1)
        coverage = condition[..., -1:]
        global_stats = condition[..., : 6 + self.palette_bins**3]
        values = torch.cat((point_values, global_stats, coverage), dim=-1)
        delta = self.residual(values)
        if self.patch_residual is not None:
            patches = self.patches(observed)
            local_query = torch.cat(
                (point_values, condition[..., :6], coverage), dim=-1
            )
            delta = delta + self.patch_residual(local_query, patches, context)
        color = (color + delta * coverage).clamp(0, 1)
        if self.affine_color is None:
            return color
        stats = torch.cat(
            (observed[:, : 6 + self.palette_bins**3], observed[:, -1:]), dim=-1
        )
        transform = self.affine_color(stats).reshape(-1, 4, 3)
        matrix, offset = transform[:, :3], transform[:, 3:4]
        adjustment = (color - 0.5) @ matrix + offset
        return (color + adjustment * coverage).clamp(0, 1)

    def forward(self, material, points, observed, context=None):
        color = self.rgb(material, points, observed, context)
        linear = torch.where(
            color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055).pow(2.4)
        )
        linear = torch.where(observed[:, None, -1:] > 0, linear, material[..., :3])
        if self.pbr_residual is None:
            return torch.cat((linear, material[..., 3:]), dim=-1)
        rough_metal = self.roughness_metallic(material, points, observed)
        return torch.cat((linear, rough_metal, material[..., 5:]), dim=-1)

    def roughness_metallic(self, material, points, observed):
        condition = observed[:, None].expand(-1, points.shape[1], -1)
        coverage = condition[..., -1:]
        values = torch.cat(
            (
                display_rgb(material[..., :3]),
                material[..., 3:],
                points,
                condition[..., : 6 + self.palette_bins**3],
                coverage,
            ),
            dim=-1,
        )
        corrected = material[..., 3:5] + self.pbr_residual(values) * coverage
        return corrected.clamp(0, 1)


def extend_palette_weights(weights, bins):
    expanded = dict(weights)
    for key in ("residual.0.weight", "pbr_residual.0.weight"):
        if key in expanded:
            old = expanded[key]
            middle = old.new_zeros(old.shape[0], bins**3)
            expanded[key] = torch.cat((old[:, :-1], middle, old[:, -1:]), dim=1)
    return expanded


def train_palette_columns(calibration):
    calibration.requires_grad_(False)
    columns = calibration.residual[0].weight.requires_grad_(True)
    mask = torch.zeros_like(columns)
    mask[:, -(calibration.palette_bins**3 + 1) : -1] = 1
    columns.register_hook(lambda gradient: gradient * mask)


def material_and_context(model, field, points, spatial_context):
    if not spatial_context:
        return model.material(field, points), None
    material, features = model.material_with_features(field, points)
    context = F.adaptive_avg_pool1d(features.flatten(0, 1).unsqueeze(1), 16)
    return material, context.reshape(*points.shape[:2], 16)


def cache_training_samples(
    model,
    dataset,
    device,
    seed,
    workers,
    palette_bins=0,
    patch_grid=0,
    spatial_context=False,
    surface_queries=None,
    include_pbr=False,
    include_color_pairs=False,
):
    dataset.epoch = seed
    # Keep these on CPU so calibration does not require the renderer and
    # texture field to stay in GPU memory for the optimization loop.
    chunks = []
    with torch.no_grad():
        for batch in make_loader(dataset, 4, workers, seed, False):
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
            nearby_weights = points.new_empty(len(points), 0)
            pairs = None
            if include_color_pairs:
                pairs = local_color_pairs(
                    batch["surface"], display_rgb(batch["material"][..., :3])
                )
            if "near_surface" in batch:
                points = torch.cat((points, batch["near_surface"].to(device)), dim=1)
                truth = torch.cat((truth, batch["near_material"].to(device)), dim=1)
                nearby_weights = torch.ones_like(batch["near_surface"][..., 0]).to(
                    device
                )
            elif surface_queries is not None:
                projected, matched = surface_queries(images, present, points)
                points = torch.cat((points, projected), dim=1)
                truth = torch.cat((truth, truth), dim=1)
                nearby_weights = matched.to(points.dtype)
            field = model.encode(images, present, tokens, text)
            material, context = material_and_context(
                model, field, points, spatial_context
            )
            color = observed_color(images, present, palette_bins, patch_grid)
            expected = display_rgb(truth[..., :3])
            if include_pbr:
                expected = torch.cat((expected, truth[..., 3:5]), dim=-1)
            captured = (
                material,
                points,
                color,
                expected,
                nearby_weights,
            )
            if context is not None:
                captured = (*captured, context.to(torch.float16))
            if pairs is not None:
                captured = (*captured, pairs)
            if "photo_albedo" in batch:
                captured = (*captured, batch["photo_albedo"])
            chunks.append(tuple(t.cpu() for t in captured))
    return tuple(torch.cat(column) for column in zip(*chunks))


def calibration_errors(
    predicted, expected, surface_count, nearby_weights, color_range_weight=0.0
):
    if color_range_weight:
        # Keep gradients on dark and bright channels when mid-tones dominate.
        channel_weights = 1 + color_range_weight * (2 * expected - 1).square()
        weighted_error = (predicted - expected).abs() * channel_weights
        surface = weighted_error[:, :surface_count].sum() / channel_weights[
            :, :surface_count
        ].sum().clamp_min(1)
        if predicted.shape[1] == surface_count:
            return surface, None
        matched = nearby_weights[..., None]
        nearby = (weighted_error[:, surface_count:] * matched).sum() / (
            channel_weights[:, surface_count:] * matched
        ).sum().clamp_min(1)
        return surface, nearby
    surface = F.l1_loss(predicted[:, :surface_count], expected[:, :surface_count])
    if predicted.shape[1] == surface_count:
        return surface, None
    errors = (
        (predicted[:, surface_count:] - expected[:, surface_count:]).abs().mean(dim=-1)
    )
    nearby = (errors * nearby_weights).sum() / nearby_weights.sum().clamp_min(1)
    return surface, nearby


def global_color_bias(predicted, expected, surface_count, nearby_weights):
    residual = predicted - expected
    surface = residual[:, :surface_count].mean(dim=1).abs().mean()
    if predicted.shape[1] == surface_count:
        return surface
    mass = nearby_weights.sum(dim=1, keepdim=True)
    nearby = (residual[:, surface_count:] * nearby_weights[..., None]).sum(dim=1)
    per_asset = (nearby / mass.clamp_min(1)).abs().mean(dim=-1)
    supported = mass.squeeze(1) > 0
    nearby = (per_asset * supported).sum() / supported.sum().clamp_min(1)
    return (surface + 0.5 * nearby) / (1 + 0.5 * supported.any())


def batch_errors(
    calibration,
    fields,
    surface_count,
    with_color_pairs=False,
    with_color_bias=False,
    color_range_weight=0.0,
):
    material, points, observed, truth, weights, *extras = fields
    context = extras[0] if calibration.spatial_context else None
    predicted = calibration.rgb(material, points, observed, context)
    surface, nearby = calibration_errors(
        predicted, truth[..., :3], surface_count, weights, color_range_weight
    )
    albedo = (
        calibration.albedo_error(observed, extras[-1])
        if calibration.patch_albedo
        else None
    )
    local = None
    if with_color_pairs:
        pairs = extras[1 if calibration.spatial_context else 0]
        local = color_contrast_error(
            predicted[:, :surface_count], truth[:, :surface_count, :3], pairs
        )
        if nearby is not None:
            partner = pairs[..., 0]
            registered = (weights > 0) & (weights.gather(1, partner) > 0)
            near_pairs = torch.stack((partner, pairs[..., 1] * registered), dim=-1)
            near_local = color_contrast_error(
                predicted[:, surface_count:], truth[:, surface_count:, :3], near_pairs
            )
            local = (local + 0.5 * near_local) / 1.5
    color_bias = (
        global_color_bias(predicted, truth[..., :3], surface_count, weights)
        if with_color_bias
        else None
    )
    return surface, nearby, albedo, local, color_bias


def pbr_errors(calibration, fields, surface_count):
    material, points, observed, truth, weights, *_ = fields
    predicted = calibration.roughness_metallic(material, points, observed)
    return calibration_errors(predicted, truth[..., 3:5], surface_count, weights)


@torch.no_grad()
def training_selection(calibration, values, device, surface_count, pbr_only=False):
    errors = []
    for offset in range(0, len(values[0]), 16):
        batch = [column[offset : offset + 16].to(device) for column in values]
        if pbr_only:
            surface, nearby = pbr_errors(calibration, batch, surface_count)
        else:
            surface, nearby, *_ = batch_errors(calibration, batch, surface_count)
        combined = surface if nearby is None else surface + 0.5 * nearby
        errors.append(combined * len(batch[0]))
    return float(torch.stack(errors).sum() / len(values[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--palette-bins", type=int, choices=(0, 3, 4, 5), default=0)
    parser.add_argument("--palette-only", action="store_true")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--from-calibration", type=Path)
    initialization.add_argument("--transfer-calibration", type=Path)
    parser.add_argument("--near-targets", type=Path)
    parser.add_argument("--surface-geometry", type=Path)
    parser.add_argument("--patch-grid", type=int, choices=(0, 4, 8), default=0)
    parser.add_argument("--spatial-context", action="store_true")
    view_mode = parser.add_mutually_exclusive_group()
    view_mode.add_argument("--balanced-view-counts", action="store_true")
    view_mode.add_argument("--single-view-only", action="store_true")
    view_mode.add_argument("--view-count", type=int, choices=range(2, 9))
    parser.add_argument("--fixed-training-views", action="store_true")
    parser.add_argument("--cache-rounds", type=int)
    parser.add_argument("--albedo-targets", type=Path)
    parser.add_argument("--pbr-only", action="store_true")
    parser.add_argument("--local-color-weight", type=float, default=0.0)
    parser.add_argument("--color-bias-weight", type=float, default=0.0)
    parser.add_argument("--color-range-weight", type=float, default=0.0)
    parser.add_argument("--affine-color", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("use a new output path and a positive epoch count")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate requires a finite positive value")
    rounds = (
        args.cache_rounds
        if args.cache_rounds is not None
        else (8 if args.balanced_view_counts else 4)
    )
    if rounds < 1 or (args.balanced_view_counts and rounds % 8):
        parser.error("balanced views require complete cycles of eight cache rounds")
    if args.near_targets and args.surface_geometry:
        parser.error(
            "select either cached query targets or reconstructed surface targets"
        )
    starting_calibration = args.from_calibration or args.transfer_calibration
    if args.palette_only and (
        not args.from_calibration
        or not args.palette_bins
        or args.affine_color
        or args.pbr_only
        or args.albedo_targets
        or args.spatial_context
    ):
        parser.error(
            "palette-only training requires a compatible baseline and new bins"
        )
    if args.affine_color and (
        not args.from_calibration
        or not args.surface_geometry
        or args.pbr_only
        or args.albedo_targets
    ):
        parser.error("--affine-color requires a baseline and reconstructed surfaces")
    if args.transfer_calibration and args.epochs < 1:
        parser.error("--transfer-calibration requires at least one fitting epoch")
    if args.pbr_only and (not starting_calibration or args.albedo_targets):
        parser.error("--pbr-only requires a starting calibration and no albedo targets")
    if (
        not np.isfinite(args.local_color_weight)
        or args.local_color_weight < 0
        or (
            args.local_color_weight
            and (args.pbr_only or not args.patch_grid or args.near_targets)
        )
    ):
        parser.error(
            "--local-color-weight requires a color patch head and paired surface indices"
        )
    if (
        not np.isfinite(args.color_bias_weight)
        or args.color_bias_weight < 0
        or (args.color_bias_weight and args.pbr_only)
    ):
        parser.error("--color-bias-weight requires base-color training")
    if (
        not np.isfinite(args.color_range_weight)
        or args.color_range_weight < 0
        or (args.color_range_weight and args.pbr_only)
    ):
        parser.error("--color-range-weight needs a nonnegative RGB training weight")
    if args.patch_grid and not (
        starting_calibration and (args.near_targets or args.surface_geometry)
    ):
        parser.error(
            "--patch-grid requires a baseline calibration and near-surface targets"
        )
    if args.spatial_context and not args.patch_grid:
        parser.error("--spatial-context requires --patch-grid")
    if args.albedo_targets:
        if not args.patch_grid:
            parser.error("--albedo-targets requires --patch-grid")
        with np.load(args.albedo_targets, allow_pickle=False) as data:
            if data["patch_grid"].item() != args.patch_grid:
                parser.error("the albedo patch grid must match --patch-grid")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    appearance_digest = file_digest(args.checkpoint)
    source = None
    if starting_calibration:
        source = torch.load(starting_calibration, map_location="cpu", weights_only=True)
        if args.from_calibration and source["appearance_sha256"] != appearance_digest:
            raise ValueError(
                "initial calibration and appearance checkpoint do not match"
            )
    state = load_checkpoint(args.checkpoint)
    cfg = ModelConfig(**state["config"])
    model = Shiyan3D(cfg).to(device).eval().requires_grad_(False)
    model.load_state_dict(state["model"])
    del state
    surface_queries = (
        MaterialSurfaceQueries(args.surface_geometry, device)
        if args.surface_geometry
        else None
    )
    surface_count = 1024
    dataset = NearSurfaceDataset if args.near_targets else TrainingDataset
    target_args = {"near_targets": args.near_targets} if args.near_targets else {}
    if args.albedo_targets:
        target_args["photo_albedo_targets"] = args.albedo_targets
    if args.single_view_only:
        view_options = {"view_count_cycle": (1,)}
    elif args.view_count is not None:
        view_options = {"view_count_cycle": (args.view_count,)}
    elif args.balanced_view_counts:
        view_options = {"view_count_cycle": tuple(range(1, 9))}
    else:
        view_options = {"single_view_probability": 0.5}
    training, validation = [
        dataset(
            args.dataset,
            split,
            cfg,
            8,
            surface_count,
            ("image",),
            seed,
            **(
                {"view_count_cycle": (8,)}
                if args.fixed_training_views and split == "train"
                else view_options
            ),
            **target_args,
        )
        for split, seed in (
            ("train", 42 if args.fixed_training_views else 234),
            ("val", 237),
        )
    ]
    if args.fixed_training_views:
        training = FixedAppearanceViews(
            training, view_options.get("view_count_cycle"), resample_supervision=True
        )
    train = [
        cache_training_samples(
            model,
            training,
            device,
            seed,
            args.workers,
            args.palette_bins,
            args.patch_grid,
            args.spatial_context,
            surface_queries,
            args.pbr_only,
            bool(args.local_color_weight),
        )
        for seed in range(rounds)
    ]
    val = cache_training_samples(
        model,
        validation,
        device,
        5,
        args.workers,
        args.palette_bins,
        args.patch_grid,
        args.spatial_context,
        surface_queries,
        args.pbr_only,
        bool(args.local_color_weight),
    )
    del model
    train = tuple(torch.cat(field) for field in zip(*train))
    if surface_queries is not None:
        print(
            json.dumps(
                {
                    "train_matched_surface_fraction": float(train[4].mean()),
                    "dev_matched_surface_fraction": float(val[4].mean()),
                }
            ),
            flush=True,
        )
    del surface_queries
    has_pbr = args.pbr_only or bool(source and source.get("pbr_residual", False))
    has_affine = args.affine_color or bool(source and source.get("affine_color", False))
    calibration = ColorCalibration(
        args.palette_bins,
        args.patch_grid,
        args.spatial_context,
        args.albedo_targets is not None,
        has_pbr,
        has_affine,
    ).to(device)
    geometry_digest = (
        file_digest(args.surface_geometry) if args.surface_geometry else None
    )
    if source is not None:
        weights = source["model"]
        previous_bins = source.get("palette_bins", 0)
        if args.palette_only and previous_bins:
            raise ValueError(
                "palette-only training adds bins to a palette-free baseline"
            )
        if args.palette_bins != previous_bins:
            if previous_bins or source.get("affine_color", False):
                raise ValueError("cannot change the resolution of an existing palette")
            weights = extend_palette_weights(weights, args.palette_bins)
        old_grid = source.get("patch_grid", 0)
        if old_grid and old_grid != args.patch_grid:
            raise ValueError("cannot change the resolution of existing color patches")
        expected = set()
        if args.affine_color and not source.get("affine_color", False):
            expected.update(("affine_color.weight", "affine_color.bias"))
        if args.patch_grid and not old_grid:
            expected.update(
                f"patch_residual.{key}"
                for key in calibration.patch_residual.state_dict()
            )
        if args.spatial_context and not source.get("spatial_context", False):
            expected.update(
                (
                    "patch_residual.context_query.weight",
                    "patch_residual.context_delta.weight",
                )
            )
        if args.albedo_targets and not source.get("patch_albedo", False):
            expected.update(
                f"patch_residual.delight.{k}"
                for k in calibration.patch_residual.delight.state_dict()
            )
        if args.pbr_only and not source.get("pbr_residual", False):
            expected.update(
                f"pbr_residual.{key}" for key in calibration.pbr_residual.state_dict()
            )
        result = calibration.load_state_dict(weights, strict=False)
        if result.unexpected_keys or set(result.missing_keys) != expected:
            raise ValueError("incompatible weights for color patch initialization")
    if args.patch_grid and not args.transfer_calibration:
        calibration.residual.requires_grad_(False)
    if args.spatial_context:
        calibration.patch_residual.requires_grad_(False)
        calibration.patch_residual.context_query.requires_grad_(True)
        calibration.patch_residual.context_delta.requires_grad_(True)
    if args.albedo_targets:
        calibration.requires_grad_(False)
        calibration.patch_residual.delight.requires_grad_(True)
    if args.pbr_only:
        calibration.requires_grad_(False)
        calibration.pbr_residual.requires_grad_(True)
    elif has_pbr:
        calibration.pbr_residual.requires_grad_(False)
    if args.affine_color:
        calibration.requires_grad_(False)
        calibration.affine_color.requires_grad_(True)
    elif has_affine:
        calibration.affine_color.requires_grad_(False)
    if args.palette_only:
        train_palette_columns(calibration)
    optimizer = torch.optim.AdamW(
        (
            parameter
            for parameter in calibration.parameters()
            if parameter.requires_grad
        ),
        lr=args.learning_rate,
        weight_decay=0.0 if args.palette_only else 0.01,
    )
    best = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs + 1):
        if epoch:
            for index in torch.randperm(len(train[0])).split(16):
                batch = [field[index].to(device) for field in train]
                albedo = None
                local = None
                color_bias = None
                if args.pbr_only:
                    surface, nearby = pbr_errors(calibration, batch, surface_count)
                else:
                    surface, nearby, albedo, local, color_bias = batch_errors(
                        calibration,
                        batch,
                        surface_count,
                        bool(args.local_color_weight),
                        bool(args.color_bias_weight),
                        args.color_range_weight,
                    )
                loss = surface if nearby is None else surface + 0.5 * nearby
                if albedo is not None:
                    loss = loss + 0.6 * albedo
                if local is not None:
                    loss = loss + args.local_color_weight * local
                if color_bias is not None:
                    loss = loss + args.color_bias_weight * color_bias
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            validation = [field.to(device) for field in val]
            surface, nearby, albedo, local, color_bias = batch_errors(
                calibration,
                validation,
                surface_count,
                bool(args.local_color_weight),
                bool(args.color_bias_weight),
            )
            if args.pbr_only:
                dev_pbr, dev_near_pbr = pbr_errors(
                    calibration, validation, surface_count
                )
        row = {"epoch": epoch, "dev_srgb_mae_255": float(255 * surface)}
        if albedo is not None:
            row["dev_albedo_patch_mae_255"] = float(255 * albedo)
        if local is not None:
            row["dev_local_color_contrast_mae_255"] = float(255 * local)
        if color_bias is not None:
            row["dev_global_color_bias_mae_255"] = float(255 * color_bias)
        score = row["dev_srgb_mae_255"]
        if nearby is not None:
            row["dev_near_srgb_mae_255"] = float(255 * nearby)
        if nearby is not None and not args.pbr_only:
            row["train_mixed_srgb_mae_255"] = 255 * training_selection(
                calibration, train, device, surface_count
            )
            score = row["train_mixed_srgb_mae_255"]
        if args.pbr_only:
            row["dev_roughness_metallic_mae"] = float(dev_pbr)
            if dev_near_pbr is not None:
                row["dev_near_roughness_metallic_mae"] = float(dev_near_pbr)
            score = training_selection(
                calibration, train, device, surface_count, pbr_only=True
            )
            row["train_mixed_roughness_metallic_mae"] = score
        if score < best and (epoch or not args.transfer_calibration):
            best = score
            save_checkpoint(
                args.output,
                {
                    "model": calibration.state_dict(),
                    "appearance_sha256": appearance_digest,
                    "palette_bins": args.palette_bins,
                    "palette_only": args.palette_only,
                    "patch_grid": args.patch_grid,
                    "spatial_context": args.spatial_context,
                    "patch_albedo": args.albedo_targets is not None,
                    "pbr_residual": has_pbr,
                    "affine_color": has_affine,
                    "transferred_calibration": str(args.transfer_calibration)
                    if args.transfer_calibration
                    else None,
                    "local_color_weight": args.local_color_weight,
                    "color_bias_weight": args.color_bias_weight,
                    "color_range_weight": args.color_range_weight,
                    "learning_rate": args.learning_rate,
                    "epoch": epoch,
                    "near_surface_supervision": args.near_targets is not None,
                    "surface_geometry_sha256": geometry_digest,
                    "balanced_view_counts": args.balanced_view_counts,
                    "single_view_only": args.single_view_only,
                    "view_count": args.view_count,
                    "fixed_training_views": args.fixed_training_views,
                    "cache_rounds": rounds,
                },
            )
        print(
            json.dumps({**row, "best": best}),
            flush=True,
        )


if __name__ == "__main__":
    main()
