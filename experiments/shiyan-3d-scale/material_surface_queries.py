"""Match reference material labels to a reconstructed surface for training."""

import torch

from native_codec import decode_geometry
from object_frame import frame_objects
from occupancy_fusion import decode_single_views, occupancy_fusion_from_checkpoint
from shape_codec import (
    codec_from_checkpoint,
    image_encoder_from_checkpoint,
    sample_mesh_lattice,
    sample_volume_logits,
)
from shiyan.three_d import ASSET_RADIUS
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint


def signed_distance(volume, points, lattice=None):
    if lattice is not None:
        return -0.02 * sample_mesh_lattice(lattice, points)
    implicit = -0.02 * sample_volume_logits(volume, points)
    boundary = points.abs().amax(dim=-1) - (ASSET_RADIUS + 0.05)
    return torch.maximum(implicit, boundary)


def distance_and_gradient(volume, points, lattice=None):
    if lattice is not None:
        logits, gradient = sample_mesh_lattice(lattice, points, return_gradient=True)
        return -0.02 * logits, -0.02 * gradient
    steps = torch.eye(3, device=points.device, dtype=points.dtype) * 0.012
    offsets = torch.cat((steps.new_zeros(1, 3), steps, -steps))
    probes = (points[..., None, :] + offsets).flatten(1, 2)
    values = signed_distance(volume, probes).reshape(*points.shape[:2], len(offsets))
    return values[..., 0], (values[..., 1:4] - values[..., 4:]) / 0.024


def project_surface_samples(volume, reference, max_distance=0.025, *, lattice=None):
    points = reference
    for _ in range(4):
        sdf, gradient = distance_and_gradient(volume, points, lattice)
        squared_slope = gradient.square().sum(dim=-1).clamp_min(1e-6)
        correction = (-sdf / squared_slope)[..., None] * gradient
        displacement = points + correction - reference
        fraction = max_distance / displacement.norm(dim=-1, keepdim=True).clamp_min(
            max_distance
        )
        points = reference + displacement * fraction
    _, gradient = distance_and_gradient(volume, points, lattice)
    direction = gradient / gradient.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    offset = direction * 0.0015
    radius = (points - reference).norm(dim=-1)
    matched = (
        (radius <= max_distance + 1e-6)
        & (signed_distance(volume, points - offset, lattice) < 0)
        & (signed_distance(volume, points + offset, lattice) > 0)
        & (points.abs().amax(dim=-1) <= ASSET_RADIUS + 0.051)
    )
    return torch.where(matched[..., None], points, reference), matched


class MaterialSurfaceQueries:
    def __init__(self, checkpoint, device):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.codec = codec_from_checkpoint(state).to(device).eval()
        self.codec.load_state_dict(state["codec"])
        self.encoder = image_encoder_from_checkpoint(state).to(device).eval()
        self.encoder.load_state_dict(state["encoder"])
        self.mesh_head = mesh_head_from_checkpoint(state, coarse_displacement=True)
        if self.mesh_head is not None:
            self.mesh_head.to(device).eval()
        self.mesh_resolution = state.get("mesh_training_resolution") or 128
        self.mesh_compact_bounds = state.get("mesh_compact_bounds", False)
        self.fusion = occupancy_fusion_from_checkpoint(state)
        if self.fusion is not None:
            self.fusion.to(device).eval()
        self.object_frame = state.get("object_frame", False)
        center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
        self.center, self.scale = center.to(device), scale.to(device)

    @torch.no_grad()
    def __call__(self, images, present, reference):
        geometry_images = (
            frame_objects(images, present) if self.object_frame else images
        )
        latent = self.encoder(geometry_images, present) * self.scale + self.center
        volume, detail = decode_geometry(self.codec, latent)
        if self.fusion is not None and images.shape[1] > 1:
            singles = decode_single_views(
                self.encoder,
                self.codec,
                images,
                present,
                self.center,
                self.scale,
                self.object_frame,
            )
            volume = self.fusion(volume, singles, present)
        lattice = None
        if self.mesh_head is not None:
            bounds = (
                self.mesh_head.mesh_bounds(volume) if self.mesh_compact_bounds else None
            )
            lattice = self.mesh_head.refined_lattice(
                volume, self.mesh_resolution, bounds=bounds, detail=detail
            )
            if bounds is not None:
                lattice = (*lattice, bounds)
        return project_surface_samples(volume, reference, lattice=lattice)
