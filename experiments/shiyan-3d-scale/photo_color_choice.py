"""Predict when a projected photo improves the existing baked base color."""

import torch
from torch import nn
from torch.nn import functional as F

from projected_color import blend_projected_colors, linear_rgb, volume_normals
from refine_appearance import display_rgb
from shiyan.three_d.camera import camera_origins
from shiyan.three_d.data import file_digest


class PhotoColorChoice(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(19, 48), nn.GELU(), nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 1)
        )

    def forward(self, features):
        return self.score(features).squeeze(-1)


def observation_features(observed, support, prior, facing):
    """Build per-photo features using only inputs available during UV baking."""
    remaining = (support.sum(0) - support).clamp_min(0)
    consensus = (
        (observed * support).sum(0) - observed * support
    ) / remaining.clamp_min(1e-6)
    observed_views = (support > 0).to(torch.int32)
    peers = observed_views.sum(0) - observed_views
    consensus = torch.where(peers > 0, consensus.clamp(0, 1), prior)
    prior = prior.expand_as(observed)
    return torch.cat(
        (
            observed,
            prior,
            (observed - prior).abs(),
            consensus,
            (observed - consensus).abs(),
            support,
            remaining,
            peers.to(prior.dtype) / 7,
            facing[..., None],
        ),
        dim=-1,
    )


def sample_color_choices(prior, baseline, points, field):
    observed, support = blend_projected_colors(
        prior, points, field.projected_views, field.volume, return_raw_observations=True
    )
    base_rgb = display_rgb(baseline[0, :, :3])
    if len(observed) == 0:
        return (
            observed,
            support,
            observed.new_empty((*observed.shape[:2], 19)),
            base_rgb,
        )
    cameras = torch.cat([view.camera for view in field.projected_views])
    directions = F.normalize(camera_origins(cameras)[:, None] - points, dim=-1)
    normals = volume_normals(field.volume, points[0])
    facing = (directions * normals).sum(dim=-1).clamp(-1, 1)
    return (
        observed,
        support,
        observation_features(observed, support, base_rgb, facing),
        base_rgb,
    )


def choose_colors(model, observed, support, features, baseline, margin, strength):
    if len(observed) == 0 or strength == 0:
        return baseline, baseline.new_zeros(len(baseline), dtype=torch.bool)
    predicted = model(features).masked_fill(support[..., 0] <= 0, torch.inf)
    error, selected = predicted.min(dim=0)
    rgb = observed[selected, torch.arange(len(baseline), device=baseline.device)]
    applied = error < -margin
    return torch.where(
        applied[:, None], baseline.lerp(rgb, strength), baseline
    ), applied


class PhotoChoiceMaterial:
    """Replace only base color and preserve the baseline PBR channels."""

    def __init__(self, weights, device, source_checkpoints):
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if state["format"] != "photo-color-choice-v1" or any(
            state["training_signature"][key] != file_digest(path)
            for key, path in source_checkpoints.items()
        ):
            raise ValueError("incompatible photo color choice checkpoint")
        self.model = PhotoColorChoice().to(device).eval()
        self.model.load_state_dict(state["model"])
        self.margin, self.strength = state["margin"], state["strength"]

    def material(self, field, points, prior, base):
        if not self.strength:
            return base
        observed, support, features, baseline = sample_color_choices(
            prior, base, points, field
        )
        colors, applied = choose_colors(
            self.model,
            observed,
            support,
            features,
            baseline,
            self.margin,
            self.strength,
        )
        rgb = torch.where(applied[:, None], linear_rgb(colors), base[0, :, :3])
        return torch.cat((rgb[None], base[..., 3:]), dim=-1)
