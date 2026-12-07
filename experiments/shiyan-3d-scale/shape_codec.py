"""Diagnose shape decoding and image conditioning with a shared 3D latent."""

import argparse
from copy import copy, deepcopy
from functools import partial
import json
from math import ceil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    Dataset,
    RandomSampler,
    SubsetRandomSampler,
    TensorDataset,
)
from torch.utils.checkpoint import checkpoint as checkpoint_activations

from object_frame import frame_objects
from photo_background_probes import background_negative_weights, photo_background_probes
from photo_correspondence import correspondence_loss
from photo_patch_correspondence import PatchCorrespondence, patch_ray_hits
from photo_ray_interval_loss import photo_ray_interval_loss
from pretrained_rgb_geometry import PretrainedRGBFeatures
from prefix_curriculum import (
    PrefixCurriculum,
    interleaved_training_batches,
    load_training_replay,
)
from native_codec import (
    DecoderContext,
    NativeShapeCodec,
    decode_geometry,
    pack_mesh_phases,
    unpack_mesh_phases,
)
from geometry_detail import (
    DETAIL_CHANNELS,
    detail_decoder,
    extend_detail_normalization,
    pack_detail,
    unpack_detail,
)
from fixed_base_color_pairs import FixedBaseColorPairs
from fixed_view_rerenders import FixedViewRerenders
from grid_boundary_supervision import GridBoundaryTargets, boundary_grid_loss
from mesh_error_replay import (
    MeshErrorReplay,
    replay_distance_margin_loss,
    replay_sign_loss,
)
from mesh_orthographic_rays import OrthographicTargets, orthographic_thickness_loss
from mesh_ray_intervals import FullRayBoundaryTargets, paired_profile_loss
from photo_ray_gap_supervision import (
    PhotoRayGapTargets,
    gaps_supported_by_photos,
    photo_ray_gap_loss,
)
from surface_lift import (
    SurfaceLift,
    camera_surface_loss,
    surface_coordinate_head,
    surface_map_loss,
    surface_prediction_maps,
)
from uniform_geometry_probes import UniformGeometryProbes
from visible_geometry_rays import (
    ViewRayFusion,
    background_ray_loss,
    photo_interval_boundary_loss,
    per_view_ray_loss,
    photo_ray_thickness_loss,
    sample_background_rays,
    sample_photo_interval_brackets,
    sample_photo_ray_thickness,
    sample_visible_rays,
    visible_ray_losses,
)
from shiyan.three_d.assets import CONTAINMENT_METHOD, Asset
from shiyan.three_d.camera import camera_frame, camera_targets
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import TrainingDataset, file_digest, image_tensor, render_views
from shiyan.three_d.mesh_head import (
    MeshDetail,
    TetrahedralMeshHead,
    mesh_detail_field,
    mesh_head_from_checkpoint,
    mesh_surface_loss,
    resize_mesh_detail,
    sample_deformed_tetrahedra,
)
from shiyan.three_d.model import ModelConfig
from shiyan.three_d.train import balanced_side_mean


class ShapeCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 24, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv3d(24, 32, 4, stride=2, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(32, 24, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose3d(24, 1, 4, stride=2, padding=1),
        )

    def encode(self, occupancy):
        return self.encoder(occupancy)

    def decode(self, code):
        return self.decoder(code)


class DetailShapeCodec(ShapeCodec):
    """Upsample the coarse field and learn an additional surface residual."""

    def __init__(
        self,
        fine_encoder=False,
        super_grid=False,
        decoder_context_depth=0,
        fine_image_grid=False,
        compact_decoder_context=False,
        patch_field_phase_side=0,
    ):
        super().__init__()
        self.compact_decoder_context = compact_decoder_context
        self.patch_field_phase_side = patch_field_phase_side
        self.context = None
        if decoder_context_depth:
            with torch.random.fork_rng(devices=[]):
                self.context = DecoderContext(24, decoder_context_depth)
        self.image_detail = None
        if fine_image_grid:
            with torch.random.fork_rng(devices=[]):
                self.image_detail = detail_decoder()
        self.detail = nn.Sequential(
            nn.ConvTranspose3d(24, 8, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose3d(8, 8, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv3d(8, 1, 3, padding=1),
        )
        nn.init.zeros_(self.detail[-1].weight)
        nn.init.zeros_(self.detail[-1].bias)
        self.fine_encoder = None
        if fine_encoder:
            self.fine_encoder = nn.Sequential(
                nn.Conv3d(1, 8, 4, stride=2, padding=1),
                nn.GELU(),
                nn.Conv3d(8, 16, 4, stride=2, padding=1),
                nn.GELU(),
                nn.Conv3d(16, 32, 4, stride=2, padding=1),
            )
            nn.init.zeros_(self.fine_encoder[-1].weight)
            nn.init.zeros_(self.fine_encoder[-1].bias)
        self.high_input = None
        self.high_detail = None
        if super_grid:
            self.high_input = nn.Conv3d(1, 1, 4, stride=2, padding=1)
            self.high_detail = nn.Sequential(
                nn.Conv3d(8, 4, 3, padding=1),
                nn.GELU(),
                nn.ConvTranspose3d(4, 1, 4, stride=2, padding=1),
            )
            for output in (self.high_input, self.high_detail[-1]):
                nn.init.zeros_(output.weight)
                nn.init.zeros_(output.bias)

    @staticmethod
    def downsample(occupancy):
        return F.interpolate(
            occupancy, scale_factor=0.5, mode="trilinear", align_corners=True
        )

    def encode_coarse(self, occupancy):
        if self.high_input is not None:
            occupancy = self.downsample(occupancy)
        return self.encoder(self.downsample(occupancy))

    def encode_detail(self, occupancy):
        if self.high_input is not None:
            occupancy = self.downsample(occupancy) + self.high_input(occupancy)
        return self.fine_encoder(occupancy)

    def encode(self, occupancy):
        coarse_code = self.encode_coarse(occupancy)
        if self.fine_encoder is not None:
            coarse_code = coarse_code + self.encode_detail(occupancy)
        return coarse_code

    def decode(self, code):
        return self._decode(code, return_mesh_detail=False)

    def decode_with_mesh_detail(self, code):
        return self._decode(code, return_mesh_detail=True)

    def decode_with_patch_field(self, code):
        return self._decode(
            code, return_mesh_detail=self.compact_decoder_context, return_patch=True
        )

    def _decode(self, code, *, return_mesh_detail, return_patch=False):
        detail = None
        if (
            self.image_detail is not None or self.patch_field_phase_side
        ) and code.shape[1] > 32:
            code, detail = code[:, :32], code[:, 32:]
        features = self.decoder[1](self.decoder[0](code))
        if self.context is not None:
            features = self.context(features)
        coarse = self.decoder[2](features)
        fine = F.interpolate(
            coarse, scale_factor=2, mode="trilinear", align_corners=True
        )
        detail_features = self.detail[:-1](features)
        fine = fine + self.detail[-1](detail_features)
        if self.high_detail is not None:
            fine = F.interpolate(
                fine, scale_factor=2, mode="trilinear", align_corners=True
            )
            fine = fine + self.high_detail(detail_features)
        patch = None
        if detail is not None and self.patch_field_phase_side:
            patch = F.interpolate(
                unpack_mesh_phases(
                    detail,
                    depth=self.patch_field_phase_side,
                    side=self.patch_field_phase_side,
                ),
                size=fine.shape[-3:],
                mode="trilinear",
                align_corners=True,
            )
            fine = fine + patch
        elif detail is not None:
            fine = fine + self.image_detail(unpack_detail(detail))
        mesh_detail = None
        if return_mesh_detail:
            zero = fine.new_zeros((len(fine), 1, 2, 2, 2))
            mesh_detail = MeshDetail(zero, detail_features)
        if return_patch:
            return fine, mesh_detail, patch
        if return_mesh_detail:
            return fine, mesh_detail
        return fine


def make_shape_codec(
    detail_grid=False,
    fine_encoder=False,
    super_grid=False,
    decoder_context_depth=0,
    fine_image_grid=False,
    compact_decoder_context=False,
    patch_field_phase_side=0,
):
    if super_grid and not (detail_grid and fine_encoder):
        raise ValueError("the 128 grid requires a fine encoder and detail grid")
    if detail_grid:
        return DetailShapeCodec(
            fine_encoder,
            super_grid,
            decoder_context_depth,
            fine_image_grid,
            compact_decoder_context,
            patch_field_phase_side,
        )
    if fine_encoder:
        raise ValueError("the fine encoder requires the detail grid")
    return ShapeCodec()


def checkpoint_patch_field_side(source):
    return source.get(
        "patch_field_phase_side", 4 if source.get("patch_field_residual", False) else 0
    )


def codec_from_checkpoint(source):
    if source.get("native_grid", False):
        return NativeShapeCodec(
            source.get("native_latent_side", 8),
            source.get("decoder_context_depth", 0),
            source.get("decoder_mesh_detail", False),
            source.get("decoder_mesh_detail_context", False),
            source.get("decoder_mesh_detail_coarse_depth", 0),
            source.get("decoder_mesh_detail_fine_z", False),
            source.get("decoder_mesh_detail_local_depth", 0),
            source.get("decoder_mesh_detail_fine_side", 0),
            source.get("decoder_mesh_detail_fine_context", False),
            source.get("decoder_mesh_detail_fine_context_depth", 0),
            source.get("decoder_mesh_compact_features", False),
        )
    detail = source.get("detail_grid", False)
    return make_shape_codec(
        detail,
        source.get("fine_encoder", False),
        source.get("super_grid", False),
        source.get("decoder_context_depth", 0),
        source.get("fine_image_grid", False),
        source.get("compact_decoder_context", False),
        checkpoint_patch_field_side(source),
    )


def latent_grid_size(
    side, detail_grid, super_grid=False, native_grid=False, native_latent_side=8
):
    if native_grid:
        return native_latent_side
    if super_grid:
        return side // 16
    return side // (8 if detail_grid else 4)


def resize_latent_grid(latent, side):
    if latent.shape[-3:] == (side,) * 3:
        return latent
    return F.interpolate(latent, size=(side,) * 3, mode="trilinear", align_corners=True)


def ridge_bridge(weights, targets, energy):
    penalty = torch.eye(len(weights), dtype=weights.dtype, device=weights.device)
    scale = weights[:-1, :-1].diagonal().mean().clamp_min(1e-6)
    penalty[-1, -1] = 0
    mapping = torch.linalg.solve(weights + 0.002 * scale * penalty, targets)
    error = (
        energy - 2 * (targets * mapping).sum() + (mapping * (weights @ mapping)).sum()
    )
    return mapping, error.clamp_min(0)


@torch.no_grad()
def initialize_latent_adapter(
    encoder, codec, training, normalization, frame, side, device
):
    adapter = encoder.latent_adapter
    encoder.latent_adapter = None
    encoder.eval()
    center, scale = normalization
    gram = torch.zeros(33, 33, dtype=torch.float64, device=device)
    targets = torch.zeros(33, 32, dtype=gram.dtype, device=device)
    energy = torch.zeros((), dtype=gram.dtype, device=device)
    voxels = 0
    try:
        for batch in DataLoader(training, batch_size=4, num_workers=4):
            images = batch["images"].to(device)
            present = batch["image_present"].to(device)
            if frame:
                images = frame_objects(images, present)
            code = (
                resize_latent_grid(encoder(images, present), encoder.latent_output_size)
                .moveaxis(1, -1)
                .reshape(-1, 32)
                .double()
            )
            occupancy = (
                batch["anchor_occupied"]
                .to(device)
                .reshape(-1, 1, side, side, side)
                .float()
            )
            target = (
                ((codec.encode(occupancy) - center) / scale)
                .moveaxis(1, -1)
                .reshape(-1, 32)
                .double()
            )
            features = F.pad(code, (0, 1), value=1)
            # Keep empty regions in the fit, while emphasizing cells carrying actual geometry.
            priority = 1 + 2 * F.max_pool3d(
                occupancy, kernel_size=side // encoder.latent_output_size
            )
            weighted = features * priority.flatten().double()[:, None]
            gram.add_(features.T @ weighted)
            targets.add_(weighted.T @ target)
            energy.add_((target.square().sum(dim=1) * priority.flatten()).sum())
            voxels += len(features)
    finally:
        encoder.latent_adapter = adapter
        encoder.train()
    mapping, error = ridge_bridge(gram, targets, energy)
    adapter.weight.zero_()
    adapter.weight[:, :, 1, 1, 1].copy_(mapping[:-1].T)
    adapter.bias.copy_(mapping[-1])
    return float(error / (32 * voxels))


def image_layers():
    channels = (3, 32, 48, 64, 96)
    layers = []
    for incoming, outgoing in zip(channels, channels[1:]):
        layers.extend(
            (
                nn.Conv2d(incoming, outgoing, 3, stride=2, padding=1),
                nn.GroupNorm(8, outgoing),
                nn.GELU(),
            )
        )
    return layers


class ImageDetailProjection(nn.Module):
    """Restore spatial evidence lost by the original four-by-four pooling."""

    def __init__(self, projection_width):
        super().__init__()
        self.reduce = nn.Conv2d(96, 32, 1, bias=False)
        self.update = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(32 * 8**2),
            nn.Linear(32 * 8**2, projection_width),
        )
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, features, coarse):
        fine = F.adaptive_avg_pool2d(features, 8)
        coarse = F.interpolate(coarse, size=fine.shape[-2:], mode="nearest")
        return self.update(self.reduce(fine - coarse))


class ShapeBasisResidual(nn.Module):
    """Read local image features into geometry directions outside the pooled projection."""

    def __init__(self, rank, dimensions, refinement_start=None):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(96, 24, 1), nn.GELU(), nn.AdaptiveAvgPool2d(8), nn.Flatten()
        )
        self.coefficients = nn.Linear(24 * 64, rank)
        nn.init.zeros_(self.coefficients.weight)
        nn.init.zeros_(self.coefficients.bias)
        self.register_buffer("basis", torch.zeros(rank, dimensions))
        self.new_direction_gain = None
        self.refinement_start = refinement_start
        self.coefficient_refinement = None
        if refinement_start is not None:
            self.coefficient_refinement = nn.Sequential(
                nn.LayerNorm(24 * 64),
                nn.Linear(24 * 64, 128),
                nn.GELU(),
                nn.Linear(128, rank - refinement_start),
            )
            nn.init.zeros_(self.coefficient_refinement[-1].weight)
            nn.init.zeros_(self.coefficient_refinement[-1].bias)

    @torch.no_grad()
    def initialize(self, projection, shape_codes, retained=0, *, shape_weights=None):
        codes = shape_codes.flatten(1).float().cpu()
        weight = projection.weight.detach().float().cpu()
        bias = projection.bias.detach().float().cpu()
        if retained:
            existing_directions = self.basis[:retained].detach().float().cpu()
            weight = torch.cat((weight, existing_directions.T), dim=1)
        existing = torch.linalg.qr(weight, mode="reduced").Q
        centered = codes - bias
        residual = centered - (centered @ existing) @ existing.T
        if shape_weights is not None:
            weights = shape_weights.detach().float().cpu()
            if (
                weights.shape != (len(codes),)
                or not torch.isfinite(weights).all()
                or (weights <= 0).any()
            ):
                raise ValueError(
                    "shape weights must be finite, positive, and per asset"
                )
            residual = residual * weights.sqrt()[:, None]
        covariance = residual @ residual.T
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        rank = len(self.basis) - retained
        selected = eigenvalues[-rank:].flip(0)
        if len(selected) != rank or selected[-1] <= eigenvalues[-1] * 1e-7:
            raise ValueError(
                "the training geometry has fewer independent shape directions"
            )
        vectors = eigenvectors[:, -rank:].flip(1)
        directions = (vectors.T @ residual) / selected.sqrt()[:, None]
        self.basis[retained:].copy_(directions)
        return {
            "rank": len(self.basis),
            "retained_directions": retained,
            "train_shapes": len(codes),
            "pooled_outside_fraction": float(
                residual.square().sum()
                / (
                    centered.square().sum()
                    if shape_weights is None
                    else (centered.square() * weights[:, None]).sum()
                )
            ),
            "covered_outside_fraction": float(selected.sum() / covariance.trace()),
        }

    def forward(self, features):
        image_features = self.spatial(features)
        coefficients = self.coefficients(image_features)
        if self.new_direction_gain is not None:
            retained, gain = self.new_direction_gain
            coefficients = torch.cat(
                (coefficients[:, :retained], gain * coefficients[:, retained:]), dim=1
            )
        if self.coefficient_refinement is not None:
            start = self.refinement_start
            residual = self.coefficient_refinement(image_features)
            coefficients = torch.cat(
                (coefficients[:, :start], coefficients[:, start:] + residual), dim=1
            )
        return coefficients @ self.basis


def photo_ray_interval_head():
    with torch.random.fork_rng(devices=[]):
        # Start the auxiliary-only and feedback models with identical ray weights.
        torch.random.default_generator.manual_seed(3974)
        return nn.Sequential(
            nn.Conv2d(96, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, 4, 1)
        )


class PhotoRayContext(nn.Module):
    """Pass predicted geometry from each photo to the spatial encoder features."""

    def __init__(self, high_resolution=False):
        super().__init__()
        self.predict = photo_ray_interval_head()
        self.project = nn.Conv2d(4, 96, 1, bias=False)
        nn.init.zeros_(self.project.weight)
        self.detail = nn.Conv2d(64, 96, 1, bias=False) if high_resolution else None

    @staticmethod
    def evidence(logits):
        near, span, fill, hit = logits.unbind(1)
        hit = hit.sigmoid()
        return torch.stack(
            (
                near.tanh() * hit,
                F.softplus(span).tanh() * hit,
                fill.sigmoid() * hit,
                hit,
            ),
            dim=1,
        )

    def forward(self, features, detail=None):
        ray_features = features
        if detail is not None:
            ray_features = self.detail(detail) + F.interpolate(
                features, size=detail.shape[-2:], mode="bilinear", align_corners=False
            )
        logits = self.predict(ray_features)
        evidence = self.evidence(logits)
        if detail is not None:
            evidence = F.adaptive_avg_pool2d(evidence, features.shape[-2:])
        return features + self.project(evidence), logits


class ImageShapeEncoder(nn.Module):
    def __init__(
        self,
        latent_size,
        view_fusion=False,
        patch_refinement=False,
        confidence_fusion=False,
        surface_lift=False,
        patch_depth=1,
        latent_adapter=False,
        detail_image_projection=False,
        ray_fusion=False,
        ray_patch_input=False,
        shape_basis_rank=0,
        latent_output_size=None,
        patch_view_context=False,
        patch_at_output=False,
        view_elevation=False,
        projection_width=256,
        surface_lift_view_context=False,
        fine_image_grid=False,
        single_view_context=False,
        fine_image_token_side=8,
        frame_context=False,
        basis_refinement_start=None,
        surface_lift_evidence_factor=1,
        surface_lift_camera_coordinates=False,
        photo_ray_context=False,
        photo_ray_context_high_res=False,
        pretrained_rgb_config=None,
        patch_photo_context=False,
        patch_field_phase_side=0,
        patch_field_fine_queries=False,
    ):
        super().__init__()
        if patch_photo_context and not (
            patch_refinement and photo_ray_context and photo_ray_context_high_res
        ):
            raise ValueError(
                "photo patch context requires high-resolution ray features"
            )
        if patch_field_phase_side and not (
            patch_photo_context and not patch_at_output and not fine_image_grid
        ):
            raise ValueError(
                "patch field residual requires coarse photo patch refinement"
            )
        self.encoder = nn.Sequential(
            *image_layers(), nn.AdaptiveAvgPool2d(4), nn.Flatten()
        )
        self.project = nn.Sequential(
            nn.Linear(96 * 16, projection_width),
            nn.GELU(),
            nn.Linear(projection_width, 32 * latent_size**3),
        )
        self.detail_image = None
        self.frame_context = None
        if frame_context:
            with torch.random.fork_rng(devices=[]):
                self.frame_context = nn.Linear(6, 96 * 16, bias=False)
                nn.init.zeros_(self.frame_context.weight)
        if detail_image_projection:
            with torch.random.fork_rng(devices=[]):
                self.detail_image = ImageDetailProjection(projection_width)
        self.elevation_head = self.elevation_context = None
        if view_elevation:
            with torch.random.fork_rng(devices=[]):
                self.elevation_head = nn.Sequential(
                    nn.Linear(96 * 16, 96), nn.GELU(), nn.Linear(96, 1), nn.Tanh()
                )
                self.elevation_context = nn.Linear(2, 96)
            nn.init.zeros_(self.elevation_context.weight)
            nn.init.zeros_(self.elevation_context.bias)
        self.latent_size = latent_size
        self.latent_output_size = latent_output_size or latent_size
        self.patch_at_output = patch_at_output
        self.fusion = None
        self.confidence = None
        if confidence_fusion:
            with torch.random.fork_rng(devices=[]):
                self.confidence = ViewConfidence()
        self.surface_lift = None
        if surface_lift:
            with torch.random.fork_rng(devices=[]):
                self.surface_lift = SurfaceLift(
                    latent_size,
                    surface_lift_view_context,
                    surface_lift_evidence_factor,
                    surface_lift_camera_coordinates,
                )
        self.latent_adapter = (
            nn.Conv3d(32, 32, 3, padding=1) if latent_adapter else None
        )
        self.patch_refinement = None
        self.patch_photo_context = None
        self.ray_fusion = None
        if ray_fusion:
            with torch.random.fork_rng(devices=[]):
                self.ray_fusion = ViewRayFusion(latent_size, ray_patch_input)
        if patch_refinement:
            with torch.random.fork_rng(devices=[]):
                self.patch_refinement = PatchShapeResidual(
                    self.latent_output_size if patch_at_output else latent_size,
                    patch_depth,
                    patch_view_context,
                    patch_side=16 if patch_photo_context else 8,
                    patch_field_phase_side=patch_field_phase_side,
                    patch_field_fine_queries=patch_field_fine_queries,
                )
                if patch_photo_context:
                    self.patch_photo_context = nn.Conv2d(64 + 4, 96, 1, bias=False)
        if view_fusion:
            self.fusion = nn.Sequential(
                nn.Conv3d(96, 32, 3, padding=1),
                nn.GELU(),
                nn.Conv3d(32, 32, 1),
            )
            nn.init.zeros_(self.fusion[-1].weight)
            nn.init.zeros_(self.fusion[-1].bias)
        self.shape_basis = None
        if shape_basis_rank:
            with torch.random.fork_rng(devices=[]):
                self.shape_basis = ShapeBasisResidual(
                    shape_basis_rank, 32 * latent_size**3, basis_refinement_start
                )
        self.fine_image = None
        if fine_image_grid:
            with torch.random.fork_rng(devices=[]):
                self.fine_image = PatchShapeResidual(
                    self.latent_output_size * 2,
                    output_channels=DETAIL_CHANNELS,
                    patch_side=fine_image_token_side,
                )
        self.single_view_context = None
        if single_view_context:
            with torch.random.fork_rng(devices=[]):
                self.single_view_context = DecoderContext(32, 2, hidden_channels=24)
        self.photo_ray_context = None
        if photo_ray_context:
            with torch.random.fork_rng(devices=[]):
                self.photo_ray_context = PhotoRayContext(photo_ray_context_high_res)
        self.pretrained_rgb = None
        if pretrained_rgb_config is not None:
            with torch.random.fork_rng(devices=[]):
                self.pretrained_rgb = PretrainedRGBFeatures(pretrained_rgb_config)

    def predict_elevation(self, features):
        pooled = F.adaptive_avg_pool2d(features, 4).flatten(1)
        return self.elevation_head(pooled).squeeze(-1)

    def encode_views(self, images, present, *, return_ray_intervals=False):
        valid = present.reshape(-1)
        framing = None
        if self.frame_context is not None:
            images, framing = frame_objects(images, present, return_context=True)
        pixels = images.flatten(0, 1)[valid]
        detail = None
        if (
            self.photo_ray_context is not None
            and self.photo_ray_context.detail is not None
        ):
            detail = self.encoder[:-5](pixels)
            raw_features = self.encoder[-5:-2](detail)
        else:
            raw_features = self.encoder[:-2](pixels)
        features = raw_features
        if self.pretrained_rgb is not None:
            features = features + self.pretrained_rgb(pixels, features.shape[-2:])
        intervals = None
        if self.photo_ray_context is not None:
            features, intervals = self.photo_ray_context(features, detail=detail)
        if self.elevation_context is not None:
            angle = self.predict_elevation(raw_features) * (torch.pi / 2)
            angle_embedding = torch.stack((angle.sin(), angle.cos()), dim=-1)
            features = (
                features + self.elevation_context(angle_embedding)[..., None, None]
            )
        coarse = self.encoder[-2](features)
        flattened = self.encoder[-1](coarse)
        if framing is not None:
            flattened = flattened + self.frame_context(framing.to(flattened.dtype))
        if self.detail_image is None:
            encoded = self.project(flattened)
        else:
            hidden = self.project[:2](flattened)
            encoded = self.project[-1](hidden + self.detail_image(features, coarse))
        if self.shape_basis is not None:
            encoded = encoded + self.shape_basis(features)
        spatial_features = raw_features
        if self.patch_photo_context is not None:
            local = torch.cat(
                (detail, self.photo_ray_context.evidence(intervals)), dim=1
            )
            spatial_features = F.interpolate(
                features, size=detail.shape[-2:], mode="bilinear", align_corners=False
            ) + self.patch_photo_context(local)
        if return_ray_intervals:
            return spatial_features, encoded, intervals
        return spatial_features, encoded

    def fuse_views(
        self,
        features,
        encoded,
        present,
        *,
        return_features=False,
        return_surface=False,
        ray_evidence=None,
        surface_teacher=None,
        patch_correspondence=None,
        fine_patch_correspondence=None,
    ):
        batch, views = present.shape
        valid = present.reshape(-1)
        codes = encoded.new_zeros(batch * views, encoded.shape[-1])
        codes[valid] = encoded
        codes = codes.reshape(batch, views, -1)
        counts = present.sum(dim=1, keepdim=True)
        pooled = codes.sum(dim=1) / counts
        latent = pooled.reshape(batch, 32, *(self.latent_size,) * 3)
        if self.confidence is not None:
            view_volumes = codes.reshape(batch, views, *latent.shape[1:])
            latent = latent + self.confidence(view_volumes, latent, present)
        if self.fusion is not None:
            missing = ~present[..., None]
            lower = codes.masked_fill(missing, torch.inf).amin(dim=1)
            upper = codes.masked_fill(missing, -torch.inf).amax(dim=1)
            evidence = torch.stack((pooled, pooled - lower, upper - pooled), dim=1)
            evidence = evidence.reshape(batch, 96, *(self.latent_size,) * 3)
            latent = latent + self.fusion(evidence) * (counts > 1).reshape(
                -1, 1, 1, 1, 1
            )
        if self.patch_refinement is not None and not self.patch_at_output:
            patch = self.patch_refinement(
                latent,
                features,
                present,
                patch_correspondence,
                fine_patch_correspondence,
            )
            if self.patch_refinement.field_residual is not None:
                update, field = patch
                latent = latent + update
            else:
                latent = latent + patch
        if self.surface_lift is not None:
            if surface_teacher is None:
                correction, maps = self.surface_lift(features, present)
            else:
                correction, maps = self.surface_lift(
                    features, present, teacher=surface_teacher
                )
            latent = latent + correction
        if self.ray_fusion is not None:
            if ray_evidence is None:
                ray_evidence = self.ray_fusion.predict(encoded, features)
            latent = latent + self.ray_fusion(ray_evidence, present)
        if self.latent_adapter is not None:
            latent = self.latent_adapter(
                resize_latent_grid(latent, self.latent_output_size)
            )
        if self.patch_refinement is not None and self.patch_at_output:
            latent = latent + self.patch_refinement(
                latent, features, present, patch_correspondence
            )
        if self.single_view_context is not None:
            single = (counts[:, 0] == 1).nonzero(as_tuple=True)[0]
            if len(single):
                latent = latent.index_copy(
                    0, single, self.single_view_context(latent[single])
                )
        if self.fine_image is not None:
            query = F.interpolate(
                latent, scale_factor=2, mode="trilinear", align_corners=False
            )
            detail = self.fine_image(query, features, present)
            latent = torch.cat((latent, pack_detail(detail)), dim=1)
        if (
            self.patch_refinement is not None
            and self.patch_refinement.field_residual is not None
        ):
            latent = torch.cat((latent, field), dim=1)
        if return_surface and self.surface_lift is not None:
            return latent, maps
        return (latent, features) if return_features else latent

    def forward(self, images, present, *, return_features=False, return_surface=False):
        features, encoded = self.encode_views(images, present)
        return self.fuse_views(
            features,
            encoded,
            present,
            return_features=return_features,
            return_surface=return_surface,
        )


class ViewConfidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Conv3d(64, 16, 1),
            nn.GELU(),
            nn.Conv3d(16, 1, 1),
        )
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, views, mean, present):
        batch, count = present.shape
        reference = mean[:, None].expand_as(views)
        evidence = torch.cat((views, views - reference), dim=2).flatten(0, 1)
        scores = self.score(evidence).reshape(batch, count, 1, *views.shape[-3:])
        valid = present[:, :, None, None, None, None]
        weights = scores.masked_fill(~valid, -torch.inf).softmax(dim=1)
        uniform = (
            torch.zeros_like(scores).masked_fill(~valid, -torch.inf).softmax(dim=1)
        )
        return ((weights - uniform) * views).sum(dim=1)


class ReadImages(nn.Module):
    def __init__(self, width, identity=False):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 8, batch_first=True)
        self.refine = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 3 * width),
            nn.GELU(),
            nn.Linear(3 * width, width),
        )
        if identity:
            for output in (self.attention.out_proj, self.refine[-1]):
                nn.init.zeros_(output.weight)
                nn.init.zeros_(output.bias)

    def forward(self, queries, image_tokens, padding, correspondence=None):
        normalized = self.query_norm(queries)
        if correspondence is not None:
            correspondence.observe(self.attention, normalized, image_tokens)
        read, _ = self.attention(
            normalized,
            image_tokens,
            image_tokens,
            key_padding_mask=padding,
            need_weights=False,
        )
        features = queries + read
        return features + self.refine(features)


class PatchShapeResidual(nn.Module):
    """Recover local evidence bypassed by the pooled image projection."""

    def __init__(
        self,
        latent_size,
        depth=1,
        view_context=False,
        output_channels=32,
        patch_side=8,
        patch_field_phase_side=0,
        patch_field_fine_queries=False,
    ):
        super().__init__()
        width = 96
        self.patch_side = patch_side
        self.positions = nn.Parameter(torch.randn(patch_side**2, width) * 0.02)
        self.locations = nn.Parameter(torch.randn(latent_size**3, width) * 0.02)
        self.context_norm = nn.LayerNorm(width)
        self.query = nn.Linear(32, width)
        self.read = ReadImages(width)
        self.repeated_reads = nn.ModuleList(
            ReadImages(width, identity=True) for _ in range(depth - 1)
        )
        self.spatial_refine = nn.ModuleList(
            nn.Conv3d(width, width, 3, padding=1, groups=width)
            for _ in range(depth - 1)
        )
        self.latent_size = latent_size
        for convolution in self.spatial_refine:
            nn.init.zeros_(convolution.weight)
            nn.init.zeros_(convolution.bias)
        self.residual = nn.Linear(width, output_channels)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.field_residual = None
        self.fine_read = None
        if patch_field_fine_queries:
            if patch_field_phase_side != 8:
                raise ValueError("fine queries require a 64-grid patch field")
            fine_width = 64
            self.fine_query = nn.Linear(width, fine_width)
            self.fine_keys = nn.Linear(width, fine_width)
            self.fine_offsets = nn.Parameter(torch.randn(1, fine_width, 2, 2, 2) * 0.02)
            self.fine_read = ReadImages(fine_width)
        if patch_field_phase_side:
            self.field_residual = (
                nn.Linear(fine_width, 4**3)
                if patch_field_fine_queries
                else nn.Linear(width, patch_field_phase_side**3)
            )
            nn.init.zeros_(self.field_residual.weight)
            nn.init.zeros_(self.field_residual.bias)
        self.view_context = ReadImages(width, identity=True) if view_context else None

    def forward(
        self, latent, features, present, correspondence=None, fine_correspondence=None
    ):
        batch, views = present.shape
        patches = (
            F.adaptive_avg_pool2d(features, self.patch_side).flatten(2).transpose(1, 2)
        )
        tokens = patches.new_zeros(batch * views, *patches.shape[1:])
        patches = self.context_norm(patches + self.positions)
        if self.view_context is not None:
            # Exchange context within each image before combining the view set.
            patches = self.view_context(patches, patches, None)
        tokens[present.flatten()] = patches
        tokens = tokens.reshape(batch, -1, patches.shape[-1])
        padding = ~present.repeat_interleave(len(self.positions), dim=1)
        queries = self.query(latent.flatten(2).transpose(1, 2)) + self.locations
        read = self.read(queries, tokens, padding, correspondence)
        for block, spatial in zip(
            self.repeated_reads, self.spatial_refine, strict=True
        ):
            read = block(read, tokens, padding, correspondence)
            grid = read.transpose(1, 2).reshape(batch, -1, *(self.latent_size,) * 3)
            read = read + spatial(grid).flatten(2).transpose(1, 2)
        latent = (
            self.residual(read)
            .transpose(1, 2)
            .reshape(batch, -1, *(self.latent_size,) * 3)
        )
        if self.field_residual is None:
            return latent
        if self.fine_read is not None:
            coarse = (
                self.fine_query(read)
                .transpose(1, 2)
                .reshape(batch, -1, *(self.latent_size,) * 3)
            )
            offsets = self.fine_offsets.repeat(1, 1, *(self.latent_size,) * 3)
            fine = F.interpolate(
                coarse, scale_factor=2, mode="trilinear", align_corners=False
            )
            queries = (fine + offsets).flatten(2).transpose(1, 2)
            fine = self.fine_read(
                queries, self.fine_keys(tokens), padding, fine_correspondence
            )
            phases = (
                self.field_residual(fine)
                .transpose(1, 2)
                .reshape(batch, 4**3, *(2 * self.latent_size,) * 3)
            )
            field = pack_mesh_phases(unpack_mesh_phases(phases), depth=8, side=8)
            return latent, field
        field = (
            self.field_residual(read)
            .transpose(1, 2)
            .reshape(batch, self.field_residual.out_features, *(self.latent_size,) * 3)
        )
        return latent, field


class SpatialImageShapeEncoder(nn.Module):
    def __init__(self, latent_size):
        super().__init__()
        width = 128
        self.encoder = nn.Sequential(
            *image_layers(), nn.AdaptiveAvgPool2d(8), nn.Conv2d(96, width, 1)
        )
        self.positions = nn.Parameter(torch.randn(64, width) * 0.02)
        self.queries = nn.Parameter(torch.randn(latent_size**3, width) * 0.02)
        self.token_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(ReadImages(width) for _ in range(3))
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32))
        self.latent_size = latent_size

    def forward(self, images, present):
        batch, views = present.shape
        valid = present.reshape(-1)
        features = self.encoder(images.flatten(0, 1)[valid]).flatten(2).transpose(1, 2)
        image_tokens = features.new_zeros(batch * views, *features.shape[1:])
        image_tokens[valid] = self.token_norm(features + self.positions)
        image_tokens = image_tokens.reshape(batch, -1, self.positions.shape[-1])
        padding = ~present.repeat_interleave(len(self.positions), dim=1)
        queries = self.queries[None].expand(batch, -1, -1)
        for block in self.blocks:
            queries = block(queries, image_tokens, padding)
        return (
            self.project(queries)
            .transpose(1, 2)
            .reshape(batch, 32, *(self.latent_size,) * 3)
        )


def make_shape_encoder(
    latent_size,
    architecture,
    view_fusion=False,
    patch_refinement=False,
    confidence_fusion=False,
    surface_lift=False,
    patch_depth=1,
    latent_adapter=False,
    detail_image_projection=False,
    ray_fusion=False,
    ray_patch_input=False,
    shape_basis_rank=0,
    latent_output_size=None,
    patch_view_context=False,
    patch_at_output=False,
    view_elevation=False,
    projection_width=256,
    surface_lift_view_context=False,
    fine_image_grid=False,
    single_view_context=False,
    fine_image_token_side=8,
    frame_context=False,
    basis_refinement_start=None,
    surface_lift_evidence_factor=1,
    surface_lift_camera_coordinates=False,
    photo_ray_context=False,
    photo_ray_context_high_res=False,
    pretrained_rgb_config=None,
    patch_photo_context=False,
    patch_field_phase_side=0,
    patch_field_fine_queries=False,
):
    if architecture == "spatial":
        if (
            single_view_context
            or frame_context
            or basis_refinement_start is not None
            or photo_ray_context
            or pretrained_rgb_config is not None
            or patch_photo_context
            or patch_field_phase_side
        ):
            raise ValueError("image context requires the pooled shape encoder")
        return SpatialImageShapeEncoder(latent_size)
    return ImageShapeEncoder(
        latent_size,
        view_fusion,
        patch_refinement,
        confidence_fusion,
        surface_lift,
        patch_depth,
        latent_adapter,
        detail_image_projection,
        ray_fusion,
        ray_patch_input,
        shape_basis_rank,
        latent_output_size,
        patch_view_context,
        patch_at_output,
        view_elevation,
        projection_width,
        surface_lift_view_context,
        fine_image_grid,
        single_view_context,
        fine_image_token_side,
        frame_context,
        basis_refinement_start,
        surface_lift_evidence_factor,
        surface_lift_camera_coordinates,
        photo_ray_context,
        photo_ray_context_high_res,
        pretrained_rgb_config,
        patch_photo_context,
        patch_field_phase_side,
        patch_field_fine_queries,
    )


def image_encoder_from_checkpoint(source):
    lattice = latent_grid_size(
        source.get("grid_size", 20),
        source.get("detail_grid", False),
        source.get("super_grid", False),
        source.get("native_grid", False),
        source.get("native_latent_side", 8),
    )
    return make_shape_encoder(
        source.get("image_latent_side", lattice),
        source.get("image_architecture", "pooled"),
        source.get("view_fusion", False),
        source.get("patch_refinement", False),
        source.get("confidence_fusion", False),
        source.get("surface_lift", False),
        source.get("patch_depth", 1),
        source.get("latent_adapter", False),
        source.get("detail_image_projection", False),
        source.get("ray_fusion", False),
        source.get("ray_patch_input", False),
        source.get("shape_basis_rank", 0),
        lattice,
        source.get("patch_view_context", False),
        source.get("patch_at_output", False),
        source.get("view_elevation", False),
        source.get("image_projection_width", 256),
        source.get("surface_lift_view_context", False),
        source.get("fine_image_grid", False),
        source.get("single_view_context", False),
        source.get("fine_image_token_side", 8),
        source.get("frame_context", False),
        source.get("basis_refinement_start"),
        source.get("surface_lift_evidence_factor", 1),
        source.get("surface_lift_camera_coordinates", False),
        source.get("photo_ray_context", False),
        source.get("photo_ray_context_high_res", False),
        source.get("pretrained_rgb_config"),
        source.get("patch_photo_context", False),
        checkpoint_patch_field_side(source),
        source.get("patch_field_fine_queries", False),
    )


@torch.no_grad()
def widen_projection_weights(encoder, weights):
    previous = weights["project.0.weight"].shape[0]
    first, _, last = encoder.project
    first.weight[:previous].copy_(weights["project.0.weight"])
    first.bias[:previous].copy_(weights["project.0.bias"])
    # New hidden units can learn immediately through their output weights.
    last.weight.zero_()
    last.weight[:, :previous].copy_(weights["project.2.weight"])
    widened = {
        **weights,
        "project.0.weight": first.weight.detach(),
        "project.0.bias": first.bias.detach(),
        "project.2.weight": last.weight.detach(),
    }
    if encoder.detail_image is not None and "detail_image.update.2.weight" in weights:
        detail = encoder.detail_image.update[-1]
        detail.weight[:previous].copy_(weights["detail_image.update.2.weight"])
        detail.bias[:previous].copy_(weights["detail_image.update.2.bias"])
        widened["detail_image.update.2.weight"] = detail.weight.detach()
        widened["detail_image.update.2.bias"] = detail.bias.detach()
    return widened


def encode_view_prefixes(encoder, images, counts, object_frame=False):
    images = images[:, : max(counts)]
    present = torch.ones(images.shape[:2], dtype=torch.bool, device=images.device)
    if object_frame:
        images = frame_objects(images, present)
    if not isinstance(encoder, ImageShapeEncoder) or len(counts) == 1:
        return {
            count: encoder(images[:, :count], present[:, :count]) for count in counts
        }
    features, codes = encoder.encode_views(images, present)
    evidence = None
    if encoder.ray_fusion is not None:
        evidence = encoder.ray_fusion.predict(codes, features)
        evidence = evidence.reshape(*present.shape, *evidence.shape[1:])
    features = features.reshape(*present.shape, *features.shape[1:])
    codes = codes.reshape(*present.shape, codes.shape[-1])
    return {
        count: encoder.fuse_views(
            features[:, :count].flatten(0, 1),
            codes[:, :count].flatten(0, 1),
            present[:, :count],
            ray_evidence=None
            if evidence is None
            else evidence[:, :count].flatten(0, 1),
        )
        for count in counts
    }


class FreshViews(Dataset):
    def __init__(self, rows, sources, labels, manifest):
        self.rows = rows
        self.sources = sources
        self.labels = labels
        self.settings = (
            manifest["image_size"],
            8,
            manifest.get("render_min_size", manifest["image_size"]),
            manifest.get("vary_camera", False),
            manifest.get("vary_aspect", False),
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        digest = self.rows[index]["digest"]
        rng = np.random.default_rng([38624, int(digest[:8], 16)])
        asset = Asset(self.sources[digest])
        images, *_ = render_views(asset, rng, *self.settings)
        probes = (
            np.random.default_rng([28104, int(digest[:8], 16)])
            .uniform(-1, 1, (16384, 3))
            .astype(np.float32)
        )
        order = np.random.default_rng(114).permutation(len(images))
        return (
            torch.stack([image_tensor(images[i]) for i in order]),
            torch.from_numpy(self.labels[digest]),
            torch.from_numpy(probes),
            torch.from_numpy(asset.contains(probes)),
        )


class IndexedTrainingDataset(TrainingDataset):
    def __getitem__(self, index):
        batch = super().__getitem__(index)
        batch["training_index"] = index
        return batch


FIXED_TRAINING_VIEW_SEED = 42


def fixed_training_view_indices(train_index, available_views):
    """Replay the epoch-zero image-only training example for one asset."""
    return np.random.default_rng([FIXED_TRAINING_VIEW_SEED, 0, train_index]).choice(
        available_views, size=8, replace=False
    )


def fixed_training_view_pool(manifest):
    size = manifest.get("fixed_training_view_pool", manifest["views"])
    if not isinstance(size, int) or not 8 <= size <= manifest["views"]:
        raise ValueError("fixed training view pool must cover at least 8 cached views")
    return size


def retained_training_margins(
    report_path, checkpoint, training, *, paired_probes=False, keep_failed=False
):
    """Measure fixed-view IoU margins, retaining accepted assets by default."""
    report = json.loads(report_path.read_text())
    view_counts = list(range(1, 9))
    if (
        report["split"] != "train"
        or report["view_source"] != "fixed-training"
        or report["view_counts"] != view_counts
        or Path(report["geometry_checkpoint"]).resolve() != checkpoint.resolve()
    ):
        raise ValueError(
            "retention requires the starting checkpoint's fixed training report"
        )
    source_rows = json.loads((training.path / "preparation.json").read_text())[
        "sources"
    ]
    names = {row["digest"]: Path(row["path"]).stem for row in source_rows}
    rows = {row["asset"]: row for row in report["rows"]}
    ordered_names = [names[row["digest"]] for row, _ in training.records]
    if not len(rows) == len(report["rows"]) == len(set(ordered_names)) == len(
        ordered_names
    ) or set(rows) != set(ordered_names):
        raise ValueError(
            "retention report must cover every training asset exactly once"
        )
    retained = []
    passed = 0
    pool = fixed_training_view_pool(training.manifest)
    dense = report.get("dense_probe_count") is not None
    scores = ("dense_mesh_iou",) if dense else ("mesh_iou",)
    if paired_probes:
        if (
            not dense
            or not 0 < report.get("paired_probe_count", 0) < report["dense_probe_count"]
        ):
            raise ValueError("paired retention needs a full two-density mesh report")
        scores += ("paired_mesh_iou",)
    for index, name in enumerate(ordered_names):
        row = rows[name]
        if (
            row["prepared_view_indices"]
            != fixed_training_view_indices(index, pool).tolist()
        ):
            raise ValueError(
                f"retention report has different training photos for {name}"
            )
        results = row["results"]
        if [entry["views"] for entry in results] != view_counts:
            raise ValueError(f"retention report is missing view counts for {name}")
        if dense and any(
            entry.get(score) is None for entry in results for score in scores
        ):
            raise ValueError(f"retention report is missing mesh scores for {name}")
        margins = None
        if all(
            entry["watertight"] and entry[scores[0]] is not None for entry in results
        ):
            view_margins = tuple(
                (
                    min(entry[score] for score in scores)
                    - (0.70 if entry["views"] == 1 else 0.90),
                    entry["views"],
                )
                for entry in results
            )
            meets_thresholds = min(view_margins)[0] >= 0
            passed += meets_thresholds
            if meets_thresholds or keep_failed:
                margins = view_margins
        retained.append(margins)
    if not 0 < passed < len(retained) or (not dense and passed != report["mesh_joint"]):
        raise ValueError("retention report must contain both passed and failed assets")
    return retained


def retained_probe_sign_loss(predicted, reference, band):
    near = reference.abs() <= band
    sign = reference.sign()
    error = (0.75 * reference.abs() - sign * predicted).clamp_min(0)
    return balanced_side_mean(error, near & (sign < 0), near & (sign > 0)).mean()


def mesh_detail_retention_loss(
    volume,
    detail,
    mesh_head,
    band,
    reference=None,
    reference_volume=None,
    *,
    guard_points=None,
    guard_sign_weight=0.0,
    truth_probes=None,
    truth_weight=0.0,
    reference_mesh_head=None,
    mesh_head_points=None,
    truth_brackets=None,
    truth_surface_weight=0.0,
    correction_replay=None,
    correction_weight=0.0,
    resolution=None,
    compact=False,
    reference_compact=False,
):
    if resolution is not None:
        detail = resize_mesh_detail(detail, resolution)
    scalar = mesh_detail_field(detail)
    shape = scalar.shape[-3:]
    reference_scalar = mesh_detail_field(reference)
    if reference_scalar is not None and reference_scalar.shape[-3:] != shape:
        reference = resize_mesh_detail(reference, shape)
        reference_scalar = mesh_detail_field(reference)
    delta = scalar if reference_scalar is None else scalar - reference_scalar
    coarse_loss = scalar.new_zeros(())
    if reference_volume is not None:
        coarse_delta = volume - reference_volume
        coarse_loss = 0.1 * coarse_delta.square().mean()
        delta = delta + F.interpolate(
            coarse_delta,
            size=shape,
            mode="trilinear",
            align_corners=True,
        )
    squared = delta[:, 0].square()
    if band is None:
        return squared.mean() + coarse_loss
    with torch.no_grad():
        teacher_head = mesh_head if reference_mesh_head is None else reference_mesh_head
        teacher_volume = volume if reference_volume is None else reference_volume
        teacher, offsets = teacher_head.refined_lattice(
            teacher_volume,
            shape,
            detail=reference,
        )
        near_surface = teacher.abs() <= band
        teacher_lattice = (teacher, offsets)
        if reference_compact and (
            guard_points is not None or mesh_head_points is not None
        ):
            bounds = teacher_head.mesh_bounds(teacher_volume)
            teacher_lattice = (
                *teacher_head.refined_lattice(
                    teacher_volume, shape, bounds=bounds, detail=reference
                ),
                bounds,
            )
        if guard_points is not None:
            reference_logits = sample_mesh_lattice(teacher_lattice, guard_points)
        if mesh_head_points is not None:
            reference_mesh_logits = sample_mesh_lattice(
                teacher_lattice, mesh_head_points
            )
        del teacher, offsets, teacher_lattice
    boundary_loss = (squared * near_surface).sum() / near_surface.sum().clamp_min(1)
    loss = boundary_loss + 0.10 * squared.mean() + coarse_loss
    if (
        guard_points is not None
        or truth_probes is not None
        or mesh_head_points is not None
        or truth_brackets is not None
        or correction_replay is not None
    ):
        lattice = refine_training_lattice(
            mesh_head, volume, shape, compact=compact, detail=detail
        )
    if guard_points is not None:
        predicted = sample_mesh_lattice(lattice, guard_points)
        loss = loss + guard_sign_weight * retained_probe_sign_loss(
            predicted, reference_logits, band
        )
    if mesh_head_points is not None:
        predicted_mesh_logits = sample_mesh_lattice(lattice, mesh_head_points)
        if compact or reference_compact:
            loss = loss + F.mse_loss(
                (predicted_mesh_logits / band).tanh(),
                (reference_mesh_logits / band).tanh(),
            )
        else:
            loss = loss + F.smooth_l1_loss(
                predicted_mesh_logits, reference_mesh_logits, beta=band
            )
    if truth_probes is not None:
        points, positive_count = truth_probes
        predicted = sample_mesh_lattice(lattice, points)
        loss = loss + truth_weight * stratified_probe_error_loss(
            predicted, positive_count
        )
    if truth_brackets is not None:
        points, signed_distance = truth_brackets
        loss = loss + truth_surface_weight * mesh_distance_bracket_loss(
            lattice, points, signed_distance
        )
    if correction_replay is not None:
        points, valid = correction_replay
        predicted = sample_mesh_lattice(lattice, points.flatten(1, 2))
        loss = loss + correction_weight * replay_sign_loss(predicted, valid)
    return loss


def same_checkpoint_value(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(same_checkpoint_value(value, b[key]) for key, value in a.items())
        )
    if isinstance(a, (tuple, list)):
        return (
            isinstance(b, type(a))
            and len(a) == len(b)
            and all(same_checkpoint_value(x, y) for x, y in zip(a, b, strict=True))
        )
    return not isinstance(b, torch.Tensor) and a == b


def retention_conditioning(state):
    conditioning = {
        key: value
        for key, value in state.items()
        if key not in {"codec", "geometry_parameters", "mesh_head"}
        and not key.startswith("decoder_")
    }
    head = state.get("mesh_head")
    conditioning["mesh_head_shapes"] = (
        {key: tuple(value.shape) for key, value in head.items()}
        if head is not None
        else None
    )
    conditioning["mesh_thin_axis_bounds"] = bool(state.get("mesh_thin_axis_bounds"))
    return conditioning


def fixed_training_dataset(training, *, resample_supervision=False):
    fixed = copy(training)
    fixed.epoch = 0
    fixed.spread_resampled_views = False
    fixed.cover_resampled_prefixes = False
    if resample_supervision:
        fixed.fixed_view_epoch = 0
    fixed.manifest = {
        **training.manifest,
        "views": fixed_training_view_pool(training.manifest),
    }
    return fixed


class MixedTrainingViews(Dataset):
    """Alternate each asset between its fixed and resampled training examples."""

    def __init__(
        self,
        training,
        *,
        resample_supervision=False,
        rerender_path=None,
        base_color_path=None,
        use_recolored_views=False,
        supervise_recolored_views=False,
    ):
        self.resampled = training
        self.fixed = fixed_training_dataset(
            training, resample_supervision=resample_supervision
        )
        self.resample_supervision = resample_supervision
        self.use_recolored_views = use_recolored_views
        self.supervise_recolored_views = supervise_recolored_views
        self.base_color_pairs = (
            FixedBaseColorPairs(
                base_color_path,
                training.path / "manifest.json",
                training.records,
                training.config.image_size,
            )
            if base_color_path is not None
            else None
        )
        self.rerenders = (
            FixedViewRerenders(
                rerender_path,
                training.path / "manifest.json",
                training.records,
                training.config.image_size,
            )
            if rerender_path is not None
            else None
        )

    def __len__(self):
        return len(self.resampled)

    def __getitem__(self, index):
        slot = (self.resampled.epoch + index) % 4
        source = self.fixed if slot % 2 else self.resampled
        if source is self.fixed and self.resample_supervision:
            self.fixed.epoch = self.resampled.epoch
        sample = source[index]
        if self.supervise_recolored_views:
            sample["original_color_images"] = sample["images"]
            sample["recolor_pair_present"] = slot == 3
        if slot == 3 and (
            self.rerenders is not None or self.base_color_pairs is not None
        ):
            expected = fixed_training_view_indices(index, self.fixed.manifest["views"])
            if self.base_color_pairs is not None:
                if self.base_color_pairs.changes_camera and sample.keys() & {
                    "view_cameras",
                    "view_indices",
                    "view_depths",
                    "view_surface_maps",
                    "photo_albedo",
                    "silhouette_points",
                }:
                    raise ValueError(
                        "recoloring alternate cameras requires view-independent training targets"
                    )
                original, recolored, _, _ = self.base_color_pairs.load(index, expected)
                sample["images"] = recolored if self.use_recolored_views else original
                if self.supervise_recolored_views:
                    sample["original_color_images"] = original
            else:
                if self.rerenders.changes_elevation and sample.keys() & {
                    "view_indices",
                    "view_depths",
                    "view_surface_maps",
                    "photo_albedo",
                    "silhouette_points",
                }:
                    raise ValueError(
                        "alternate elevations require view-independent training targets"
                    )
                images, cameras, dimensions = self.rerenders.load(index, expected)
                sample["images"] = images
                if cameras is not None and "view_cameras" in sample:
                    sizes = torch.as_tensor(dimensions)
                    sample["view_cameras"] = camera_targets(
                        torch.as_tensor(cameras, dtype=torch.float32), sizes.float()
                    )
                    if "view_dimensions" in sample:
                        sample["view_dimensions"] = sizes.to(sample["view_dimensions"])
        return sample


def load_optimized_latents(path, manifest, checkpoint, records, latent_size, device):
    with np.load(path, allow_pickle=False) as archive:
        digests = archive["digests"].tolist()
        codes = archive["codes"]
        if (
            archive["manifest_sha256"].item() != file_digest(manifest)
            or archive["geometry_sha256"].item() != file_digest(checkpoint)
            or len(set(digests)) != len(digests)
            or set(digests) != {row["digest"] for row, _ in records}
            or codes.shape != (len(digests), 32, latent_size, latent_size, latent_size)
            or not np.isfinite(codes).all()
        ):
            raise ValueError(
                "optimized geometry codes must match this decoder and training split"
            )
    index = {digest: row for row, digest in enumerate(digests)}
    order = [index[row["digest"]] for row, _ in records]
    return torch.as_tensor(codes[order], dtype=torch.float32, device=device)


def shape_basis_cohort_weights(additions, records):
    added = json.loads(additions.read_text())["sources"]
    priority = {row["digest"] for row in added}
    training = [row["digest"] for row, _ in records]
    if len(priority) != len(added) or not priority < set(training) or not priority:
        raise ValueError(
            "shape basis additions must be a distinct subset of training assets"
        )
    weights = torch.ones(len(training))
    mask = torch.tensor([digest in priority for digest in training])
    weights[mask] = int((~mask).sum()) / int(mask.sum())
    return weights, mask


def shape_basis_coefficient_loss(code, full_code, target, directions, active):
    """Supervise the new directions without averaging across the entire latent grid."""
    prefix_error = (code[active] - target[active]).flatten(1) @ directions.T
    full_error = (full_code[active] - target[active]).flatten(1) @ directions.T
    return 0.5 * (prefix_error.square().mean() + full_error.square().mean())


def image_encoder_state_dict(encoder):
    weights = encoder.state_dict()
    shape_basis = getattr(encoder, "shape_basis", None)
    if shape_basis is not None and shape_basis.new_direction_gain is not None:
        retained, gain = shape_basis.new_direction_gain
        for suffix in ("weight", "bias"):
            name = f"shape_basis.coefficients.{suffix}"
            tensor = weights[name]
            weights[name] = torch.cat(
                (tensor[:retained], gain * tensor[retained:]), dim=0
            )
    return weights


@torch.no_grad()
def resume_shape_basis_gain(shape_basis, retained, gain):
    """Restore a training gain from checkpoint coefficients that already include it."""
    shape_basis.coefficients.weight[retained:].div_(gain)
    shape_basis.coefficients.bias[retained:].div_(gain)
    shape_basis.new_direction_gain = retained, gain


def volume_loss(logits, labels):
    logits = logits.flatten(1)
    occupied = labels.flatten(1) > 0
    error = F.binary_cross_entropy_with_logits(
        logits, occupied.to(logits.dtype), reduction="none"
    )
    balanced = balanced_side_mean(error, occupied, ~occupied)
    probability = logits.sigmoid()
    overlap = (probability * occupied).sum(dim=1)
    return (
        balanced
        + 1
        - (2 * overlap + 1) / (probability.sum(dim=1) + occupied.sum(dim=1) + 1)
    ).mean()


def sample_volume_logits(volume, points):
    """Sample XYZ-ordered codec logits with PyTorch's ZYX grid convention."""
    grid = points[..., [2, 1, 0]][:, :, None, None]
    return F.grid_sample(volume, grid, align_corners=True, padding_mode="border")[
        :, 0, :, 0, 0
    ]


def patch_field_correction_loss(volume, patch, points, target):
    correction = sample_volume_logits(patch, points)
    previous = sample_volume_logits(volume.detach(), points) - correction.detach()
    inside = target.bool()
    wrong = (previous > 0) != inside
    signed = (previous + correction) * (inside.to(previous.dtype) * 2 - 1)
    penalty = F.softplus(-signed * 0.25)
    masks = torch.stack((wrong & inside, wrong & ~inside), dim=1)
    counts = masks.sum(-1)
    wrong_cost = (penalty[:, None] * masks).sum(-1) / counts.clamp_min(1)
    keep = ~wrong
    preserve = (penalty * keep).sum(dim=-1) / keep.sum(dim=-1).clamp_min(1)
    return wrong_cost.sum() / counts.gt(0).sum().clamp_min(1) + 0.25 * preserve.mean()


def sample_probe_logits(volume, points, deformed_lattice=None):
    if deformed_lattice is not None:
        return sample_mesh_lattice(deformed_lattice, points)
    return sample_volume_logits(volume, points)


def sample_mesh_lattice(lattice, points, *, return_slope=False, return_gradient=False):
    bounds = lattice[2] if len(lattice) == 3 else None
    return sample_deformed_tetrahedra(
        *lattice[:2],
        points,
        bounds=bounds,
        return_slope=return_slope,
        return_gradient=return_gradient,
    )


def sample_stratified_probe_logits(volume, points, lattice, distance_temperature):
    if distance_temperature is None:
        return sample_probe_logits(volume, points, lattice)
    logits, slope = sample_mesh_lattice(lattice, points, return_slope=True)
    # Use distance to the local affine surface for the occupancy transition.
    # Treat its slope as fixed so the loss updates the boundary, rather than
    # rewarding a change in the slope used to normalize the same logit.
    return logits / (slope.detach().clamp_min(25) * distance_temperature)


def sample_uniform_probe_logits(volume, points, lattice, distance_temperature):
    if distance_temperature is None:
        return sample_probe_logits(volume, points, lattice), None
    logits, slope = sample_mesh_lattice(lattice, points, return_slope=True)
    overlap_logits = logits / (slope.detach().clamp_min(25) * distance_temperature)
    return logits, overlap_logits


def refine_training_lattice(
    mesh_head, volume, resolution, *, compact=False, detail=None
):
    bounds = mesh_head.mesh_bounds(volume) if compact else None
    if compact or detail is not None or isinstance(resolution, (tuple, list)):
        # Recompute the dense refiner during backpropagation to avoid
        # retaining its dense intermediate volumes across both image prefixes.
        lattice = checkpoint_activations(
            mesh_head.refined_lattice,
            volume,
            resolution,
            use_reentrant=False,
            preserve_rng_state=False,
            bounds=bounds,
            detail=detail,
        )
    else:
        lattice = mesh_head.refined_lattice(volume, resolution)
    return (*lattice, bounds) if compact else lattice


def probe_probability(logits, hard):
    probability = logits.sigmoid()
    if hard:
        # Use the exported isosurface threshold in the loss value. Keep the
        # sigmoid derivative so occupancy changes still train the model.
        probability = (logits > 0).to(logits.dtype) + (
            probability - probability.detach()
        )
    return probability


def uniform_probe_loss(
    logits, occupied, *, hard=False, overlap_logits=None, negative_weights=None
):
    probability = probe_probability(
        logits if overlap_logits is None else overlap_logits, hard
    )
    intersection = (probability * occupied).sum(dim=-1)
    if negative_weights is None:
        union = probability.sum(dim=-1) + occupied.sum(dim=-1) - intersection
    else:
        union = occupied.sum(dim=-1) + (
            probability * ~occupied.bool() * negative_weights
        ).sum(dim=-1)
    overlap_error = 1 - (1 + intersection) / (1 + union)
    targets = F.binary_cross_entropy_with_logits(
        logits, occupied.to(logits.dtype), reduction="none"
    )
    sign_error = balanced_side_mean(targets, occupied, ~occupied)
    return (overlap_error + 0.25 * sign_error).mean()


def stratified_probe_loss(logits, positive_count, fraction, *, hard=False):
    positive, negative = logits[:, :positive_count], logits[:, positive_count:]
    intersection = fraction * probe_probability(positive, hard).mean(dim=1)
    union = fraction + (1 - fraction) * probe_probability(negative, hard).mean(dim=1)
    smoothing = 1 / logits.shape[1]
    overlap_error = 1 - (intersection + smoothing) / (union + smoothing)
    has_positive, has_negative = fraction > 0, fraction < 1
    sign_error = (
        has_positive * F.softplus(-positive).mean(dim=1)
        + has_negative * F.softplus(negative).mean(dim=1)
    ) / (has_positive.to(logits.dtype) + has_negative)
    return (overlap_error + 0.25 * sign_error).mean()


def stratified_probe_iou(logits, positive_count, occupied_fraction):
    positive, negative = logits[:, :positive_count], logits[:, positive_count:]
    overlap = occupied_fraction * (positive > 0).to(logits.dtype).mean(dim=1)
    excess = (1 - occupied_fraction) * (negative > 0).to(logits.dtype).mean(dim=1)
    union = occupied_fraction + excess
    return overlap / torch.where(union > 0, union, 1.0)


def stratified_probe_lovasz_loss(logits, positive_count, occupied_fraction):
    """Lovász hinge for Jaccard loss with the probes' world-volume weights."""
    labels = torch.arange(logits.shape[1], device=logits.device) < positive_count
    occupied_fraction = occupied_fraction.to(logits.dtype)[:, None]
    mass = torch.where(
        labels,
        occupied_fraction / positive_count,
        (1 - occupied_fraction) / (logits.shape[1] - positive_count),
    )
    errors, order = (1 - torch.where(labels, logits, -logits)).sort(
        dim=1, descending=True, stable=True
    )
    ordered_labels = labels.expand_as(order).gather(1, order)
    ordered_mass = mass.gather(1, order)
    lost = (ordered_mass * ordered_labels).cumsum(dim=1)
    excess = (ordered_mass * ~ordered_labels).cumsum(dim=1)
    union = occupied_fraction + excess
    intersection = (occupied_fraction - lost).clamp_min(0)
    jaccard = torch.where(
        union > 0, 1 - intersection / union.clamp_min(torch.finfo(logits.dtype).tiny), 0
    )
    steps = jaccard - F.pad(jaccard[:, :-1], (1, 0))
    return (errors.relu() * steps).sum(dim=1).mean()


def mesh_error_replay_loss(
    lattice, targets, indices, present, margin_distance=None, exterior_priority=None
):
    counts = present.sum(dim=1)
    points, valid = targets.draw(indices, counts)
    if margin_distance is not None:
        logits, slopes = sample_mesh_lattice(
            lattice, points.flatten(1, 2), return_slope=True
        )
        return replay_distance_margin_loss(
            logits,
            slopes,
            valid,
            targets.distances[indices, counts - 1],
            margin_distance,
        )
    logits = sample_mesh_lattice(lattice, points.flatten(1, 2))
    outside_weights = None
    if exterior_priority is not None:
        outside_distance = targets.distances[indices, counts - 1, 1]
        outside_weights = 1 + 2 * (outside_distance / exterior_priority).clamp_max(1)
    return replay_sign_loss(logits, valid, outside_weights)


def stratified_probe_error_loss(logits, positive_count, occupied_fraction=None):
    """Supervise wrong probe signs, optionally weighting by estimated error volume."""
    signed = (logits[:, :positive_count], -logits[:, positive_count:])
    losses = []
    error_rates = []
    for values in signed:
        wrong = values.detach() <= 0
        violation = F.softplus(-values)
        losses.append((violation * wrong).sum(dim=1) / wrong.sum(dim=1).clamp_min(1))
        if occupied_fraction is not None:
            error_rates.append(wrong.to(logits.dtype).mean(dim=1))
    if occupied_fraction is None:
        return (0.5 * (losses[0] + losses[1])).mean()
    missed = occupied_fraction * error_rates[0]
    excess = (1 - occupied_fraction) * error_rates[1]
    error_volume = missed + excess
    # Spend half the weight on volume and keep half balanced between the sides.
    excess_share = excess / torch.where(error_volume > 0, error_volume, 1)
    excess_weight = 0.25 + 0.5 * excess_share
    return ((1 - excess_weight) * losses[0] + excess_weight * losses[1]).mean()


def local_occupied_loss(volume, points, valid, lattice=None):
    occupancy = sample_probe_logits(volume, points, lattice)
    cost = F.softplus(-occupancy).mean(dim=1)
    return (cost * valid).sum() / valid.sum().clamp_min(1)


def hard_empty_probe_loss(logits, occupied, allowed=None):
    """Supervise empty probes most likely to turn into spurious surface."""
    limit = min(1024, logits.shape[-1])
    empty = ~occupied if allowed is None else (~occupied & allowed)
    ranked = logits.masked_fill(~empty, -torch.inf).topk(limit, dim=-1).values
    budget = (occupied.sum(dim=-1) // 4).clamp(min=min(16, limit), max=limit)
    selected = torch.arange(limit, device=logits.device) < budget[:, None]
    return ((F.softplus(ranked) * selected).sum(dim=-1) / budget).mean()


def outside_reference_margin(target, points, margin):
    """Find probes outside a conservative box neighborhood of reference occupancy."""
    # Dilate each grid axis so even diagonally adjacent occupied sites are retained.
    radius = ceil(margin * (target.shape[-1] - 1) / 2)
    width = 2 * radius + 1
    neighborhood = target
    for axis in range(3):
        kernel = tuple(width if index == axis else 1 for index in range(3))
        padding = tuple(radius if index == axis else 0 for index in range(3))
        neighborhood = F.max_pool3d(neighborhood, kernel, stride=1, padding=padding)
    return sample_volume_logits(neighborhood, points) <= 0


def optimized_boundary_loss(predicted, reference, occupied):
    valid = ((reference > 0) == occupied) & (reference.abs() <= 4.0)
    error = F.smooth_l1_loss(predicted, reference, reduction="none")
    return balanced_side_mean(error, valid & occupied, valid & ~occupied).mean()


def optimized_mesh_repair_loss(predicted, teacher, occupied):
    polarity = occupied.to(predicted.dtype) * 2 - 1
    predicted_margin = predicted * polarity
    corrected = (teacher.detach() * polarity >= 0.25) & (
        predicted_margin.detach() < 0.25
    )
    deficit = (0.25 - predicted_margin).clamp_min(0)
    errors = F.smooth_l1_loss(
        deficit, torch.zeros_like(deficit), beta=0.5, reduction="none"
    )
    return balanced_side_mean(
        errors, corrected & occupied, corrected & ~occupied
    ).mean()


def recolored_mesh_repair_loss(
    encoder, codec, images, masks, predictions, points, labels, normalization
):
    losses = []
    for present, predicted in zip(masks, predictions, strict=True):
        with torch.no_grad():
            code = encoder(images, present)
            if normalization is not None:
                center, scale = normalization
                code = code * scale + center
            original = sample_volume_logits(codec.decode(code), points)
        losses.append(optimized_mesh_repair_loss(predicted, original, labels))
    return torch.stack(losses).mean()


def orthographic_loss(volume, target):
    probability = volume.sigmoid()
    costs = []
    for axis in (2, 3, 4):
        silhouette = volume.amax(dim=axis).flatten(1)
        visible = target.amax(dim=axis).flatten(1) > 0
        outline = uniform_probe_loss(silhouette, visible)
        observed_thickness = target.sum(dim=axis).log1p()
        thickness = F.smooth_l1_loss(
            probability.sum(dim=axis).log1p(), observed_thickness, beta=0.25
        )
        costs.append(outline + 0.4 * thickness)
    return torch.stack(costs).mean()


def view_evidence_loss(joint_logits, single_logits, truth, present):
    polarity = truth.to(joint_logits.dtype) * 2 - 1
    margins = single_logits.detach() * polarity[:, None]
    individual_margin = margins.masked_fill(~present[..., None], -torch.inf).amax(dim=1)
    reliable = individual_margin >= 0.25
    deficit = (individual_margin.clamp(max=2) - joint_logits * polarity).clamp_min(0)
    cost = F.smooth_l1_loss(
        deficit, torch.zeros_like(deficit), beta=0.25, reduction="none"
    )
    retained = balanced_side_mean(cost, reliable & truth, reliable & ~truth).mean()
    # A correct joint prediction can contain evidence neither single view retained.
    novel = individual_margin <= 0
    missed = F.softplus(-joint_logits * polarity)
    recovered = balanced_side_mean(missed, novel & truth, novel & ~truth).mean()
    return retained + 0.5 * recovered


class ShortViewGeometryTeacher:
    def __init__(self, primary, secondary, device, object_frame):
        self.models = []
        for state in (primary, secondary):
            if bool(state.get("object_frame")) != object_frame or state.get(
                "occupancy_fusion"
            ):
                raise ValueError(
                    "short-view teachers must share image framing and direct decoding"
                )
            with torch.random.fork_rng(devices=[]):
                image_encoder = image_encoder_from_checkpoint(state)
                codec = codec_from_checkpoint(state)
            image_encoder.load_state_dict(state["encoder"])
            codec.load_state_dict(state["codec"])
            center, scale = state.get("normalization") or (
                torch.zeros(1),
                torch.ones(1),
            )
            self.models.append(
                (
                    image_encoder.to(device).eval().requires_grad_(False),
                    codec.to(device).eval().requires_grad_(False),
                    center.to(device),
                    scale.to(device),
                )
            )

    @torch.no_grad()
    def __call__(self, images, present, points):
        predictions = []
        for image_encoder, codec, center, scale in self.models:
            code = image_encoder(images, present)
            predictions.append(
                sample_volume_logits(codec.decode(code * scale + center), points)
            )
        primary, secondary = predictions
        return primary, torch.lerp(primary, secondary, 0.25)


def short_view_teacher_loss(student, primary, blended, truth):
    polarity = truth.to(student.dtype) * 2 - 1
    primary_margin = primary.detach() * polarity
    blended_margin = blended.detach() * polarity
    corrected = (primary_margin <= 0) & (blended_margin > 0)
    desired = blended_margin.clamp(0.1, 1.0)
    deficit = (desired - student * polarity).clamp_min(0)
    penalty = F.smooth_l1_loss(
        deficit, torch.zeros_like(deficit), beta=0.25, reduction="none"
    )
    return balanced_side_mean(penalty, corrected & truth, corrected & ~truth).mean()


@torch.no_grad()
def separate_view_predictions(
    encoder, codec, images, present, points, normalization, encoded_views=None
):
    rows, views = torch.where(present)
    evidence = points.new_zeros((*present.shape, points.shape[1]))
    for selected in torch.arange(len(rows), device=rows.device).split(4):
        batch, view = rows[selected], views[selected]
        mask = torch.ones((len(selected), 1), dtype=torch.bool, device=present.device)
        if encoded_views is None:
            code = encoder(images[batch, view][:, None], mask)
        else:
            features, codes = encoded_views
            code = encoder.fuse_views(features[selected], codes[selected], mask)
        if normalization is not None:
            center, scale = normalization
            code = code * scale + center
        evidence[batch, view] = sample_volume_logits(codec.decode(code), points[batch])
    return evidence


def view_geometry_losses(
    volume, present, rays, ray_valid, background, background_valid, *, lattice=None
):
    hits = sample_probe_logits(volume, rays.flatten(1, -2), lattice).reshape_as(
        ray_valid
    )
    surface, free = visible_ray_losses(hits, ray_valid, present)
    empty = sample_probe_logits(volume, background.flatten(1, -2), lattice).reshape_as(
        background_valid
    )
    return surface, free, background_ray_loss(empty, background_valid, present)


def surface_volume_loss(volume, points, signed_distance):
    logits = sample_volume_logits(volume, points)
    occupied = signed_distance < 0
    error = F.binary_cross_entropy_with_logits(
        logits, occupied.to(logits.dtype), reduction="none"
    )
    near = signed_distance.abs() <= 0.08
    sign = balanced_side_mean(error, occupied & near, ~occupied & near).mean()
    predicted_sdf = -0.02 * logits
    # Distances are reliable close to the surface. Away from it, keep the
    # existing lattice occupancy objective in charge of the volume.
    distances = F.smooth_l1_loss(
        predicted_sdf, signed_distance, beta=0.02, reduction="none"
    )
    distance = (distances * near).sum() / near.sum().clamp_min(1)
    return sign + 5.0 * distance


def sample_bracket_distances(volume, points):
    return (-0.02 * sample_volume_logits(volume, points.flatten(1, 2))).reshape(
        points.shape[:-1]
    )


def bracket_distance_loss(predicted, signed_distance):
    distances = F.smooth_l1_loss(predicted, signed_distance, beta=0.008)
    sides = signed_distance[..., 1:].flatten(1)
    predicted_sides = predicted[..., 1:].reshape_as(sides)
    margins = sides.abs().clamp(max=0.006)
    violation = (margins - sides.sign() * predicted_sides).clamp_min(0)
    sign = balanced_side_mean(violation, sides < 0, sides > 0).mean()
    return 25 * distances + 10 * sign


def surface_bracket_loss(volume, points, signed_distance):
    return bracket_distance_loss(
        sample_bracket_distances(volume, points), signed_distance
    )


def mesh_bracket_loss(lattice, points, signed_distance):
    predicted = -0.02 * sample_mesh_lattice(lattice, points.flatten(1, 2))
    return bracket_distance_loss(predicted.reshape_as(signed_distance), signed_distance)


def mesh_distance_bracket_loss(lattice, points, signed_distance):
    predicted = mesh_signed_distance(lattice, points.flatten(1, 2))
    return bracket_distance_loss(predicted.reshape_as(signed_distance), signed_distance)


def mesh_photo_ray_gap_loss(lattice, points, valid, *, robust=False):
    sampled, slope = sample_mesh_lattice(
        lattice, points.flatten(1, -2), return_slope=True
    )
    shape = points.shape[:-1]
    return photo_ray_gap_loss(
        sampled.reshape(shape), slope.reshape(shape), points, valid, robust=robust
    )


def mesh_signed_distance(lattice, points, gradient_scale=None):
    logits, slope = sample_mesh_lattice(lattice, points, return_slope=True)
    return mesh_logit_distance(logits, slope, gradient_scale)


def mesh_logit_distance(logits, slope, gradient_scale):
    # The signed distance to a non-flat tetrahedron's affine zero plane is
    # logit divided by its gradient magnitude. Bound the step in flat cells.
    distance = -logits / slope.clamp_min(25)
    if gradient_scale is not None:
        # Preserve the distance in the loss while making the update in logit
        # space independent of the current local slope.
        surrogate = -logits / gradient_scale
        distance = distance.detach() + (surrogate - surrogate.detach())
    return distance


def mesh_grid_local_iou_loss(logits, points, occupied):
    sides = 8
    cells = ((points + 1) * (sides / 2)).long().clamp(0, sides - 1)
    x, y, z = cells.unbind(dim=-1)
    groups = (x * sides + y) * sides + z
    sums = logits.new_zeros((len(logits), sides**3))
    probability = logits.sigmoid()
    intersection = sums.scatter_add(1, groups, probability * occupied)
    union = sums.scatter_add(1, groups, torch.where(occupied, 1, probability))
    counts = sums.scatter_add(1, groups, torch.ones_like(logits))
    valid = counts >= 8
    loss = (1 - (1 + intersection) / (1 + union)) * valid
    return (loss.sum(dim=1) / valid.sum(dim=1).clamp_min(1)).mean()


def mesh_grid_boundary_loss(
    lattice,
    points,
    signed_distance,
    gradient_scale=None,
    local_iou_weight=0.0,
    *,
    sdf_logit_scale=None,
    wrong_sign_weight=0.0,
    wrong_sign_linear_weight=0.0,
):
    if sdf_logit_scale is None:
        logits, slope = sample_mesh_lattice(lattice, points, return_slope=True)
        distance = mesh_logit_distance(logits, slope, gradient_scale)
    else:
        logits = sample_mesh_lattice(lattice, points)
        distance = -logits / sdf_logit_scale
    errors = 50 * F.smooth_l1_loss(
        distance, signed_distance, beta=0.008, reduction="none"
    )
    loss = errors.mean()
    if wrong_sign_weight or wrong_sign_linear_weight:
        # Balance missing material and excess material among misclassified sites.
        occupied = signed_distance < 0
        predicted = logits.detach() > 0
        missed = occupied & ~predicted
        excess = (signed_distance > 0) & predicted
        if wrong_sign_weight:
            loss = (
                loss
                + wrong_sign_weight * balanced_side_mean(errors, missed, excess).mean()
            )
        if wrong_sign_linear_weight:
            # Keep a corrective gradient for small errors that cross the surface.
            violation = torch.where(occupied, distance, -distance)
            loss = (
                loss
                + 50
                * wrong_sign_linear_weight
                * balanced_side_mean(violation, missed, excess).mean()
            )
    if local_iou_weight:
        loss = loss + local_iou_weight * mesh_grid_local_iou_loss(
            logits, points, signed_distance < 0
        )
    return loss


def mesh_orthographic_losses(lattice, rays, expected_thickness, interior):
    logits = sample_mesh_lattice(lattice, rays.flatten(1, 2))
    projection = orthographic_thickness_loss(
        logits.reshape(rays.shape[:-1]), expected_thickness
    )
    if interior is None:
        return projection, projection.new_zeros(())
    points, thin, outside = interior
    inside = sample_mesh_lattice(lattice, points.flatten(1, 2)).reshape_as(thin)
    error = F.softplus(-inside)
    if outside is not None:
        outside_logits = sample_mesh_lattice(lattice, outside.flatten(1, 2))
        error = error + F.softplus(outside_logits.reshape_as(thin))
    thin_loss = (error * thin).sum() / thin.sum().clamp_min(1)
    return projection, thin_loss


def mesh_interval_boundary_loss(lattice, samples):
    logits, slope = sample_mesh_lattice(
        lattice, samples.flatten(1, -2), return_slope=True
    )
    logits = logits.reshape(samples.shape[:-1])
    boundary, inside, outside = logits.unbind(dim=-1)
    distance = mesh_logit_distance(boundary, slope.reshape_as(logits)[..., 0], None)
    position = F.smooth_l1_loss(distance, torch.zeros_like(distance), beta=0.004)
    sides = (F.softplus(-inside) + F.softplus(outside)).mean()
    return 50 * position + 0.25 * sides


def mesh_paired_ray_profile_loss(lattice, points, *, balance_sides=False):
    logits = sample_mesh_lattice(lattice, points.flatten(1, 2))
    return paired_profile_loss(
        logits.reshape(points.shape[:-1]), points, balance_sides=balance_sides
    )


def bracket_normal_targets(points, signed_distance):
    centers, inward, outward = points.unbind(dim=-2)
    axis = outward - inward
    span = axis.norm(dim=-1)
    directions = axis / span[..., None].clamp_min(1e-6)
    reliable = (span > 1e-6) & (signed_distance[..., 1] <= -0.25 * span)
    reliable = reliable & (signed_distance[..., 2] >= 0.25 * span)
    return centers, directions, reliable


@torch.no_grad()
def match_surface_normals(surface, points, signed_distance):
    centers, directions, valid = bracket_normal_targets(points, signed_distance)
    distance = torch.cdist(surface, centers)
    distance = distance.masked_fill(~valid[:, None], torch.inf)
    nearest_distance, nearest = distance.min(dim=-1)
    normals = directions.gather(1, nearest[..., None].expand(-1, -1, 3))
    return normals * (nearest_distance <= 0.025)[..., None]


def normal_alignment_loss(gradients, directions, reliable, *, eps):
    unit = F.normalize(gradients, dim=-1, eps=eps)
    cosine = (unit * directions).sum(dim=-1).clamp(-1, 1)
    loss = (1 - cosine) * reliable
    return (loss.sum(dim=-1) / reliable.sum(dim=-1).clamp_min(1)).mean()


def surface_normal_loss(volume, points, signed_distance):
    centers, directions, reliable = bracket_normal_targets(points, signed_distance)
    step = 1 / (volume.shape[-1] - 1)
    offsets = torch.eye(3, device=volume.device, dtype=centers.dtype) * step
    probes = centers[..., None, :] + torch.cat((offsets, -offsets))
    reliable = reliable & (probes.abs().amax(dim=(-1, -2)) <= 1)
    values = sample_bracket_distances(volume, probes)
    positive, negative = values.chunk(2, dim=-1)
    gradients = (positive - negative) / (2 * step)
    return normal_alignment_loss(gradients, directions, reliable, eps=0.03)


def mesh_surface_normal_loss(lattice, points, signed_distance, gradient_scale=None):
    centers, directions, reliable = bracket_normal_targets(points, signed_distance)
    _, gradient = sample_mesh_lattice(lattice, centers, return_gradient=True)
    if gradient_scale is not None:
        # Occupancy logits increase inward. A signed distance grows outward.
        distance_gradient = -gradient / gradient_scale
        error = F.smooth_l1_loss(
            distance_gradient, directions, reduction="none", beta=0.25
        ).sum(dim=-1)
        return (
            (error * reliable).sum(dim=-1) / reliable.sum(dim=-1).clamp_min(1)
        ).mean()
    return normal_alignment_loss(-gradient, directions, reliable, eps=1.5)


def bracket_transfer_loss(prefix, full, target):
    # Transfer only surface triples that agree with the true inside/outside boundary.
    with torch.no_grad():
        prefix_error = (prefix - target).abs().mean(dim=-1)
        full_error = (full - target).abs().mean(dim=-1)
        prefix_signs = ((prefix * target > 0) | (target == 0)).all(dim=-1)
        full_signs = ((full * target > 0) | (target == 0)).all(dim=-1)
        prefix_teaches = (
            prefix_signs & (prefix_error < 0.012) & (prefix_error + 0.002 < full_error)
        )
        full_teaches = (
            full_signs & (full_error < 0.012) & (full_error + 0.002 < prefix_error)
        )
    from_full = F.smooth_l1_loss(
        prefix, full.detach(), beta=0.008, reduction="none"
    ).mean(dim=-1)
    from_prefix = F.smooth_l1_loss(
        full, prefix.detach(), beta=0.008, reduction="none"
    ).mean(dim=-1)
    amount = (from_full * full_teaches + from_prefix * prefix_teaches).sum(dim=-1)
    count = (full_teaches | prefix_teaches).sum(dim=-1)
    return 25 * (amount / count.clamp_min(1)).mean()


def view_gate_errors(
    logits,
    target,
    present,
    sharpness=1.0,
    *,
    relative_volume=False,
    incorrect_only=False,
    linear_wrong_gradient=False,
):
    flat = logits.flatten(1)
    occupied = target.flatten(1)
    scaled = flat * sharpness
    predicted = scaled.sigmoid()
    if incorrect_only or linear_wrong_gradient:
        signs = flat > 0
        # Keep the exact occupancy gate in the forward pass. For wrong signs,
        # the linear surrogate matches sigmoid's slope at zero without saturating.
        surrogate = scaled * 0.25 if linear_wrong_gradient else predicted
        predicted = signs.to(predicted.dtype) + (surrogate - surrogate.detach()) * (
            signs != occupied.bool()
        )
    overlap = (predicted * occupied).sum(dim=1)
    reference = occupied.sum(dim=1)
    union = predicted.sum(dim=1) + reference - overlap
    goal = torch.where(present.sum(dim=1) == 1, 0.7, 0.9)
    if relative_volume:
        # Normalize the same IoU violation by the reference mass, so predicting
        # extra volume cannot dilute the penalty through the union denominator.
        excess = (goal * union - overlap).clamp_min(0) / reference.clamp_min(1)
        return excess.log1p().square() * (reference > 0) / goal
    soft_iou = overlap / union.clamp_min(1e-6)
    return (goal - soft_iou).clamp_min(0).square() / goal


def view_gate_loss(logits, target, present, sharpness=1.0):
    return view_gate_errors(logits, target, present, sharpness).mean()


def occupancy_margin_losses(logits, target, present):
    values = logits.flatten(1).float()
    occupied = target.flatten(1).bool()
    reference = occupied.sum(dim=1)
    false_positive = (values > 0) & ~occupied
    false_negative = (values <= 0) & occupied
    goal_tenths = torch.where(present.sum(dim=1) == 1, 7, 9)
    # IoU >= g requires FN + g * FP <= (1 - g) * reference.
    budget = reference * (10 - goal_tenths)
    excess_active = false_positive.sum(dim=1) * goal_tenths > budget
    missing_active = false_negative.sum(dim=1) * 10 > budget
    normalizer = reference.clamp_min(1)
    excess = ((values * false_positive).sum(dim=1) / normalizer).log1p()
    missing = ((-values * false_negative).sum(dim=1) / normalizer).log1p()
    nonempty = reference > 0
    return (excess * (excess_active & nonempty)).mean(), (
        missing * missing_active
    ).mean()


def paired_view_gate_errors(prefix, full, secondary_weight=0.0):
    primary = torch.maximum(prefix, full)
    if secondary_weight:
        primary = primary + secondary_weight * torch.minimum(prefix, full)
    return primary


def local_volume_loss(logits, target):
    probability = logits.sigmoid()
    overlap = probability * target
    scores = []
    for divisor in (16, 8):
        width = max(2, logits.shape[-1] // divisor)
        stride = max(1, width // 2)
        expected = F.avg_pool3d(target, width, stride)
        estimated = F.avg_pool3d(probability, width, stride)
        intersection = F.avg_pool3d(overlap, width, stride)
        dice = (2 * intersection) / (expected + estimated).clamp_min(1e-6)
        weight = (expected > 0) * (1 - expected).clamp_min(0.05).sqrt()
        per_asset = ((1 - dice) * weight).flatten(1).sum(dim=1)
        weight_sum = weight.flatten(1).sum(dim=1)
        scores.append((per_asset / weight_sum.clamp_min(1)).mean())
    return sum(scores) / len(scores)


def coarse_probe_mass_loss(logits, points, occupied):
    """Compare occupied counts in coarse world cells, including empty cells."""
    soft = (logits.float() * 2).sigmoid()
    signed = logits > 0
    hard = signed.to(soft.dtype)
    # Correct the cell count without pushing correctly classified probes across zero.
    predicted = hard + (soft - soft.detach()) * (signed != occupied)
    expected = occupied.to(soft.dtype)
    total = (hard + expected).sum(dim=-1).clamp_min(1)
    finest = ((points + 1) * 2).long().clamp(0, 3)
    scores = []
    for side in (2, 4):
        x, y, z = (finest // (4 // side)).unbind(dim=-1)
        cells = (x * side + y) * side + z
        difference = soft.new_zeros((len(logits), side**3)).scatter_add(
            1, cells, predicted - expected
        )
        scores.append(difference.abs().sum(dim=-1) / total)
    return torch.stack(scores).mean()


def paired_prefix_mask(present):
    weights = present.new_tensor([3, 3, 1, 1, 1, 1, 1], dtype=torch.float32)
    sizes = torch.multinomial(weights, len(present), replacement=True) + 1
    positions = torch.arange(present.shape[1], device=present.device)
    return present & (positions[None] < sizes[:, None])


def occupancy_mass_loss(logits, target):
    predicted_count = logits.flatten(1).float().sigmoid().sum(dim=1)
    reference_count = target.flatten(1).float().sum(dim=1)
    # Relative error matters even for a shell occupying very few lattice cells.
    return F.smooth_l1_loss(predicted_count.log1p(), reference_count.log1p(), beta=0.25)


def occupancy_distribution_loss(logits, target):
    """Compare where occupied volume lies along each world axis."""
    probability = logits.float().sigmoid()
    expected = target.float()
    predicted_mass = probability.sum(dim=(1, 2, 3, 4)).clamp_min(1e-6)
    reference_mass = expected.sum(dim=(1, 2, 3, 4))
    valid = reference_mass > 0
    distances = []
    for cross_section in ((1, 3, 4), (1, 2, 4), (1, 2, 3)):
        predicted = probability.sum(dim=cross_section).cumsum(dim=-1)
        reference = expected.sum(dim=cross_section).cumsum(dim=-1)
        gap = (
            predicted / predicted_mass[:, None]
            - reference / reference_mass.clamp_min(1)[:, None]
        )
        distances.append(2 * gap[:, :-1].abs().mean(dim=-1))
    return (torch.stack(distances).mean(dim=0) * valid).sum() / valid.sum().clamp_min(1)


def adapt_fine_codec(codec, volumes, device, batch_size, epochs):
    codec.requires_grad_(False)
    for module in (
        codec.fine_encoder,
        codec.detail,
        codec.high_input,
        codec.high_detail,
    ):
        if module is not None:
            module.requires_grad_(True)
    parameters = [
        parameter for parameter in codec.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(parameters, lr=0.001)
    loader = DataLoader(volumes, batch_size=batch_size, shuffle=True)
    for epoch in range(epochs):
        losses = []
        for (target,) in loader:
            target = target.to(device)
            coarse = codec.encode_coarse(target)
            correction = codec.encode_detail(target)
            prediction = codec.decode(coarse + correction)
            loss = (
                volume_loss(prediction, target)
                + 0.1 * occupancy_mass_loss(prediction, target)
                + 0.02 * correction.square().mean()
                + 0.2 * volume_loss(codec.decode(coarse), target)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print(
                json.dumps(
                    {
                        "codec_adaptation_epoch": epoch + 1,
                        "loss": float(torch.stack(losses).mean()),
                    }
                ),
                flush=True,
            )


def image_geometry_loss(prediction, depth):
    foreground = depth > 0
    logits, distance = prediction.unbind(1)
    mask_loss = F.binary_cross_entropy_with_logits(
        logits, foreground.to(logits.dtype), reduction="none"
    )
    mask = balanced_side_mean(
        mask_loss.flatten(1), foreground.flatten(1), (~foreground).flatten(1)
    )
    distance_loss = F.smooth_l1_loss(distance + 2.7, depth, beta=0.05, reduction="none")
    weight = foreground.to(distance_loss.dtype)
    depth_error = (distance_loss * weight).sum((1, 2)) / weight.sum((1, 2)).clamp(min=1)
    return mask.mean(), depth_error.mean()


def visible_camera_depth(surface_maps, cameras):
    origin, forward, _, _ = camera_frame(cameras)
    delta = surface_maps[:, :3].movedim(1, -1) - origin[:, None, None]
    depth = (delta * forward[:, None, None]).sum(dim=-1)
    return torch.where(surface_maps[:, 3] >= 0.5, depth, 0)


def relative_depth_loss(prediction, depth):
    occupied = depth > 0
    error = prediction[:, 1] + 2.7 - depth
    count = occupied.sum(dim=(1, 2), keepdim=True).clamp_min(1)
    centered = error - (error * occupied).sum(dim=(1, 2), keepdim=True) / count
    cost = F.smooth_l1_loss(
        centered, torch.zeros_like(centered), beta=0.05, reduction="none"
    )
    return ((cost * occupied).sum(dim=(1, 2)) / count.flatten()).mean()


def iou(logits, labels):
    predicted, occupied = logits.flatten(1) > 0, labels.flatten(1) > 0
    return (predicted & occupied).sum(dim=1) / (predicted | occupied).sum(dim=1).clamp(
        min=1
    )


@torch.inference_mode()
def assess(
    codec,
    encoder,
    sets,
    device,
    grid_size,
    batch_size,
    normalization=None,
    view_counts=(1, 4, 8),
    object_frame=False,
):
    report = {}
    for split, dataset in sets.items():
        modes = (None,) if encoder is None else view_counts
        by_count = {count: [] for count in modes}
        uniform = {count: [] for count in modes if count is not None}
        for batch in DataLoader(dataset, batch_size=batch_size, num_workers=4):
            labels = (
                batch[int(encoder is not None)]
                .to(device)
                .reshape(-1, 1, *(grid_size,) * 3)
            )
            codes = (
                encode_view_prefixes(
                    encoder, batch[0].to(device), view_counts, object_frame
                )
                if encoder is not None
                else {}
            )
            for count in modes:
                if count is None:
                    latent = codec.encode(labels)
                else:
                    latent = codes[count]
                    if normalization is not None:
                        center, scale = normalization
                        latent = latent * scale + center
                volume = codec.decode(latent)
                by_count[count].append(iou(volume, labels).cpu())
                if count is not None:
                    logits = sample_volume_logits(volume, batch[2].to(device))
                    uniform[count].append(iou(logits, batch[3].to(device)).cpu())
        for count, scores in by_count.items():
            values = torch.cat(scores)
            key = split if count is None else f"{split}_{count}_views"
            report[key] = {"mean": float(values.mean()), "min": float(values.min())}
            if count is not None:
                independent = torch.cat(uniform[count])
                threshold = 0.7 if count == 1 else 0.9
                report[key].update(
                    uniform_mean=float(independent.mean()),
                    uniform_min=float(independent.min()),
                    meeting_iou=int((independent >= threshold).sum()),
                )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--codec-epochs", type=int, default=100)
    parser.add_argument("--image-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--normalize-latent", action="store_true")
    parser.add_argument("--from-codec", type=Path)
    parser.add_argument("--bridge-from", type=Path)
    parser.add_argument("--continue-images", action="store_true")
    parser.add_argument("--object-frame", action="store_true")
    parser.add_argument("--image-lr", type=float, default=0.0005)
    parser.add_argument("--depth-targets", type=Path)
    parser.add_argument("--view-fusion", action="store_true")
    parser.add_argument("--patch-refinement", action="store_true")
    parser.add_argument("--patch-depth", type=int, default=1)
    parser.add_argument("--patch-view-context", action="store_true")
    parser.add_argument("--patch-photo-context", action="store_true")
    parser.add_argument("--patch-correspondence-weight", type=float, default=0.0)
    parser.add_argument(
        "--patch-correspondence-full-image-share", type=float, default=0.0
    )
    parser.add_argument("--patch-field-residual-weight", type=float, default=0.0)
    parser.add_argument("--patch-field-phase-side", type=int, choices=(4, 8))
    parser.add_argument("--patch-field-fine-queries", action="store_true")
    parser.add_argument(
        "--patch-field-fine-correspondence-weight", type=float, default=0.0
    )
    parser.add_argument("--patch-at-output", action="store_true")
    parser.add_argument("--patch-only", action="store_true")
    parser.add_argument("--detail-image-projection", action="store_true")
    parser.add_argument("--confidence-fusion", action="store_true")
    parser.add_argument("--surface-map-targets", type=Path)
    parser.add_argument("--photo-ray-interval-targets", type=Path)
    parser.add_argument("--photo-ray-interval-weight", type=float, default=0.0)
    parser.add_argument("--photo-ray-context", action="store_true")
    parser.add_argument("--photo-ray-context-high-res", action="store_true")
    parser.add_argument("--photo-background-negative-share", type=float, default=0.0)
    parser.add_argument("--pretrained-rgb-backbone", type=Path)
    parser.add_argument("--photo-ray-boundary-weight", type=float, default=0.0)
    parser.add_argument("--photo-ray-thickness-weight", type=float, default=0.0)
    parser.add_argument("--photo-ray-gap-targets", type=Path)
    parser.add_argument("--photo-ray-gap-weight", type=float, default=0.0)
    parser.add_argument("--photo-ray-gap-robust", action="store_true")
    parser.add_argument("--photo-ray-gap-visibility", type=Path)
    parser.add_argument("--surface-lift-view-context", action="store_true")
    parser.add_argument("--fine-image-grid", action="store_true")
    parser.add_argument("--fine-image-token-side", type=int, choices=(8, 16))
    parser.add_argument("--photo-match-targets", type=Path)
    parser.add_argument("--photo-match-weight", type=float, default=0.16)
    parser.add_argument("--photo-location-weight", type=float, default=0.0)
    parser.add_argument("--view-depth-weight", type=float, default=0.0)
    parser.add_argument("--view-elevation-weight", type=float, default=0.0)
    parser.add_argument("--visible-ray-weight", type=float, default=0.0)
    parser.add_argument("--visible-ray-targets", type=Path)
    parser.add_argument("--mesh-visible-rays", action="store_true")
    parser.add_argument("--ray-fusion-weight", type=float, default=0.0)
    parser.add_argument("--ray-patch-input", action="store_true")
    parser.add_argument("--surface-brackets", type=Path)
    parser.add_argument("--bracket-weight", type=float, default=0.55)
    parser.add_argument("--refined-bracket-share", type=float, default=0.0)
    parser.add_argument("--deformed-brackets", action="store_true")
    parser.add_argument("--mesh-normalized-brackets", action="store_true")
    parser.add_argument("--deformed-probes", action="store_true")
    parser.add_argument("--hard-iou-probes", action="store_true")
    parser.add_argument("--mesh-probe-distance-temperature", type=float)
    parser.add_argument("--mesh-uniform-iou-temperature", type=float)
    parser.add_argument("--mesh-subvoxel-correction", action="store_true")
    parser.add_argument(
        "--mesh-spatial-basis", type=int, nargs=2, metavar=("RANK", "SIDE")
    )
    parser.add_argument("--mesh-metric-offset", action="store_true")
    parser.add_argument("--train-mesh-metric-offset-only", action="store_true")
    parser.add_argument("--mesh-compact-correction", action="store_true")
    parser.add_argument("--train-compact-correction-only", action="store_true")
    parser.add_argument("--compact-decoder-context", action="store_true")
    parser.add_argument("--mesh-compact-features", action="store_true")
    parser.add_argument("--decoder-mesh-detail", action="store_true")
    parser.add_argument("--decoder-mesh-detail-only", action="store_true")
    parser.add_argument("--tune-retained-decoder", action="store_true")
    parser.add_argument("--retained-mesh-head-lr-ratio", type=float)
    parser.add_argument("--retained-image-projection-lr-ratio", type=float)
    parser.add_argument("--retained-image-detail-lr-ratio", type=float)
    parser.add_argument("--retained-image-features-lr-ratio", type=float)
    parser.add_argument("--decoder-mesh-detail-context", action="store_true")
    parser.add_argument("--decoder-mesh-detail-coarse-depth", type=int)
    parser.add_argument("--decoder-mesh-detail-fine-z", action="store_true")
    parser.add_argument("--decoder-mesh-detail-fine-side", type=int)
    parser.add_argument("--decoder-mesh-detail-fine-context", action="store_true")
    parser.add_argument("--decoder-mesh-detail-fine-context-depth", type=int)
    parser.add_argument("--decoder-mesh-detail-local-depth", type=int)
    parser.add_argument("--detail-retention-report", type=Path)
    parser.add_argument("--detail-retention-paired-probes", action="store_true")
    parser.add_argument(
        "--detail-retention-fallback-checkpoint", type=Path, action="append", default=[]
    )
    parser.add_argument(
        "--detail-retention-fallback-report", type=Path, action="append", default=[]
    )
    parser.add_argument("--detail-retention-guard-margin", type=float)
    parser.add_argument("--detail-retention-all-guard-prefixes", action="store_true")
    parser.add_argument("--detail-retention-guard-hard-single", action="store_true")
    parser.add_argument("--detail-retention-sign-weight", type=float, default=0.0)
    parser.add_argument("--detail-retention-truth-weight", type=float, default=0.0)
    parser.add_argument("--detail-retention-surface-weight", type=float, default=0.0)
    parser.add_argument(
        "--detail-retention-fallback-replay-weight", type=float, default=0.0
    )
    parser.add_argument("--detail-retention-band", type=float)
    parser.add_argument("--mesh-probe-error-weight", type=float, default=0.0)
    parser.add_argument("--mesh-probe-lovasz-weight", type=float, default=0.0)
    parser.add_argument("--mesh-probe-error-by-volume", action="store_true")
    parser.add_argument("--mesh-error-replay", type=Path)
    parser.add_argument("--mesh-error-replay-weight", type=float, default=0.0)
    parser.add_argument("--mesh-error-replay-margin-distance", type=float)
    parser.add_argument("--mesh-error-replay-exterior-priority", type=float)
    parser.add_argument("--surface-normal-weight", type=float, default=0.0)
    parser.add_argument("--mesh-surface-normal-weight", type=float, default=0.0)
    parser.add_argument("--mesh-surface-gradient-scale", type=float)
    parser.add_argument("--view-count-cycle", type=int, nargs="+", choices=range(1, 9))
    parser.add_argument("--paired-prefix", action="store_true")
    parser.add_argument("--adaptive-prefix", action="store_true")
    parser.add_argument("--adaptive-prefix-stratified", action="store_true")
    parser.add_argument("--adaptive-prefix-temperature", type=float, default=0.13)
    parser.add_argument("--hard-asset-replay", type=float, default=0.0)
    parser.add_argument("--training-replay-schedule", type=Path)
    parser.add_argument("--interleave-training-replay", action="store_true")
    parser.add_argument("--paired-boundary-share", type=float, default=0.0)
    parser.add_argument("--view-transfer-weight", type=float, default=0.0)
    parser.add_argument("--view-transfer-on-mesh", action="store_true")
    parser.add_argument("--gate-weight", type=float, default=0.0)
    parser.add_argument("--gate-sharpness", type=float, default=1.0)
    parser.add_argument("--paired-secondary-gate-weight", type=float, default=0.0)
    parser.add_argument("--gate-on-uniform-probes", action="store_true")
    parser.add_argument("--gate-relative-volume", action="store_true")
    parser.add_argument("--gate-incorrect-only", action="store_true")
    parser.add_argument("--gate-linear-wrong-gradient", action="store_true")
    parser.add_argument("--excess-occupancy-weight", type=float, default=0.0)
    parser.add_argument("--missing-occupancy-weight", type=float, default=0.0)
    parser.add_argument("--optimized-field-weight", type=float, default=0.0)
    parser.add_argument("--optimized-mesh-weight", type=float, default=0.0)
    parser.add_argument("--latent-weight", type=float, default=0.25)
    parser.add_argument("--optimized-latent-targets", type=Path)
    parser.add_argument("--shape-basis-rank", type=int, default=0)
    parser.add_argument("--shape-basis-additions", type=Path)
    parser.add_argument("--shape-basis-coefficient-weight", type=float, default=0.0)
    parser.add_argument("--shape-basis-training-gain", type=float, default=1.0)
    parser.add_argument("--shape-basis-resume-retained", type=int)
    parser.add_argument("--shape-basis-expand-resumed", action="store_true")
    parser.add_argument("--shape-basis-refinement", action="store_true")
    parser.add_argument("--optimized-latent-source", type=Path)
    parser.add_argument("--shape-basis-only", action="store_true")
    parser.add_argument("--learn-shape-basis", action="store_true")
    parser.add_argument("--local-volume-weight", type=float, default=0.0)
    parser.add_argument("--coarse-probe-mass-weight", type=float, default=0.0)
    parser.add_argument("--orthographic-weight", type=float, default=0.0)
    parser.add_argument("--occupancy-distribution-weight", type=float, default=0.0)
    parser.add_argument("--mesh-orthographic-targets", type=Path)
    parser.add_argument("--mesh-full-ray-targets", type=Path)
    parser.add_argument("--mesh-paired-ray-profiles", action="store_true")
    parser.add_argument("--mesh-ray-profile-balance-sides", action="store_true")
    parser.add_argument("--mesh-orthographic-weight", type=float, default=0.5)
    parser.add_argument("--mesh-interval-boundary-weight", type=float, default=0.0)
    parser.add_argument("--mesh-thin-interior-weight", type=float, default=0.0)
    parser.add_argument("--mesh-thin-brackets", action="store_true")
    parser.add_argument("--mass-weight", type=float, default=0.0)
    parser.add_argument("--surface-weight", type=float, default=0.0)
    parser.add_argument("--grid-boundary-targets", type=Path)
    parser.add_argument("--grid-boundary-weight", type=float, default=0.5)
    parser.add_argument("--mesh-grid-boundary-targets", type=Path)
    parser.add_argument("--mesh-grid-boundary-samples", type=int, default=0)
    parser.add_argument("--mesh-grid-spatial-bins", type=int, default=0)
    parser.add_argument("--mesh-grid-hard-sites", type=Path)
    parser.add_argument("--mesh-grid-hard-by-view", action="store_true")
    parser.add_argument("--mesh-grid-boundary-weight", type=float, default=1.0)
    parser.add_argument("--mesh-grid-target-resolution", type=int)
    parser.add_argument("--mesh-grid-gradient-scale", type=float)
    parser.add_argument("--mesh-grid-sdf-logit-scale", type=float)
    parser.add_argument("--mesh-grid-local-iou-weight", type=float, default=0.0)
    parser.add_argument("--mesh-grid-wrong-sign-weight", type=float, default=0.0)
    parser.add_argument("--mesh-grid-wrong-sign-linear-weight", type=float, default=0.0)
    parser.add_argument("--uniform-probes", type=Path)
    parser.add_argument("--uniform-probe-count", type=int, default=16384)
    parser.add_argument("--stratified-positive-probes", type=int, default=0)
    parser.add_argument("--stratified-interior-probes", type=Path)
    parser.add_argument("--local-occupied-weight", type=float, default=0.0)
    parser.add_argument("--hard-empty-weight", type=float, default=0.0)
    parser.add_argument("--hard-empty-margin", type=float, default=0.0)
    parser.add_argument("--short-prefix-share", type=float, default=0.0)
    parser.add_argument(
        "--short-prefix-counts",
        type=int,
        nargs="+",
        choices=range(1, 8),
        default=(1, 2),
        help="counts eligible for reserved short-prefix slots, repeated for higher weight",
    )
    parser.add_argument("--balance-prefix-elevation", action="store_true")
    parser.add_argument("--uniform-probe-weight", type=float, default=0.5)
    parser.add_argument("--view-evidence-weight", type=float, default=0.0)
    parser.add_argument("--short-view-teacher", type=Path)
    parser.add_argument("--short-view-teacher-weight", type=float, default=0.0)
    parser.add_argument("--tune-decoder", action="store_true")
    parser.add_argument("--decoder-lr-ratio", type=float, default=0.15)
    parser.add_argument("--detail-grid", action="store_true")
    parser.add_argument("--fine-encoder", action="store_true")
    parser.add_argument("--super-grid", action="store_true")
    parser.add_argument("--super-grid-only", action="store_true")
    parser.add_argument("--skip-image-assessment", action="store_true")
    parser.add_argument("--save-image-epochs", type=int, nargs="+", default=[])
    parser.add_argument("--fixed-training-examples", action="store_true")
    parser.add_argument("--resample-fixed-supervision", action="store_true")
    parser.add_argument("--mesh-surface-weight", type=float, default=0.0)
    parser.add_argument("--mesh-surface-local-planes", action="store_true")
    parser.add_argument("--mesh-refined-probes", action="store_true")
    parser.add_argument("--mesh-coarse-displacement", action="store_true")
    parser.add_argument("--mesh-compact-bounds", action="store_true")
    parser.add_argument("--mesh-thin-axis-bounds", action="store_true")
    mesh_sizes = parser.add_mutually_exclusive_group()
    mesh_sizes.add_argument("--mesh-training-resolution", type=int)
    mesh_sizes.add_argument("--mesh-training-shape", type=int, nargs=3)
    parser.add_argument("--image-projection-width", type=int)
    parser.add_argument("--frame-context", action="store_true")
    parser.add_argument("--decoder-context-depth", type=int)
    parser.add_argument("--geometry-parameter-limit", type=int)
    parser.add_argument("--mix-training-views", action="store_true")
    parser.add_argument("--spread-resampled-views", action="store_true")
    parser.add_argument("--mixed-view-epoch-offset", type=int, default=0)
    parser.add_argument("--cover-resampled-prefixes", action="store_true")
    parser.add_argument("--cover-resampled-groups", action="store_true")
    parser.add_argument("--fixed-appearance-cache", type=Path)
    parser.add_argument("--base-color-view-cache", type=Path)
    parser.add_argument("--recolored-shape-views", action="store_true")
    parser.add_argument("--recolor-repair-weight", type=float, default=0.0)
    parser.add_argument("--native-grid", action="store_true")
    parser.add_argument("--codec-adaptation-epochs", type=int, default=0)
    parser.add_argument(
        "--image-architecture", choices=("pooled", "spatial"), default="pooled"
    )
    parser.add_argument(
        "--view-counts", type=int, nargs="+", choices=range(1, 9), default=[1, 4, 8]
    )
    parser.add_argument(
        "--surface-lift-evidence-factor", type=int, choices=(1, 2), default=1
    )
    parser.add_argument("--surface-lift-teacher-share", type=float, default=0.0)
    parser.add_argument("--surface-lift-camera-coordinates", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.surface_lift_teacher_share <= 1 or (
        args.surface_lift_teacher_share
        and not (
            args.surface_map_targets
            and args.surface_lift_view_context
            and args.paired_prefix
        )
    ):
        parser.error(
            "surface teacher guidance requires paired visible-surface training"
        )
    if args.surface_lift_camera_coordinates and not (
        args.surface_map_targets and args.surface_lift_view_context
    ):
        parser.error("camera-coordinate lifting requires visible-surface supervision")
    if args.surface_lift_evidence_factor > 1 and not args.surface_map_targets:
        parser.error("finer surface evidence requires visible surface maps")
    if args.surface_lift_view_context and (
        not args.surface_map_targets or args.image_architecture != "pooled"
    ):
        parser.error(
            "surface lift view context requires a pooled encoder and surface maps"
        )
    if len(set(args.save_image_epochs)) != len(args.save_image_epochs) or any(
        epoch < 1 or epoch >= args.image_epochs for epoch in args.save_image_epochs
    ):
        parser.error("choose distinct intermediate epochs before the final image epoch")
    if min(args.codec_epochs, args.image_epochs, args.batch_size) < 1:
        parser.error("epoch counts and batch size must be positive")
    if args.image_projection_width is not None and (
        args.image_projection_width < 1 or args.image_architecture != "pooled"
    ):
        parser.error(
            "--image-projection-width requires a positive width and pooled encoder"
        )
    if args.geometry_parameter_limit is not None and args.geometry_parameter_limit < 1:
        parser.error("--geometry-parameter-limit must be positive")
    if args.grid_boundary_targets and (
        not np.isfinite(args.grid_boundary_weight) or args.grid_boundary_weight <= 0
    ):
        parser.error("grid boundary supervision requires a positive weight")
    if args.view_count_cycle and set(args.view_count_cycle) != set(range(1, 9)):
        parser.error("--view-count-cycle must include all counts from 1 to 8")
    if args.paired_prefix and args.view_count_cycle:
        parser.error(
            "--paired-prefix draws a full view set before selecting its prefix"
        )
    if not np.isfinite(args.mesh_surface_weight) or args.mesh_surface_weight < 0:
        parser.error("--mesh-surface-weight must be finite and nonnegative")
    if args.mesh_surface_local_planes and not (
        args.mesh_surface_weight and args.surface_brackets
    ):
        parser.error(
            "local surface planes require a mesh surface loss and signed brackets"
        )
    if args.mesh_subvoxel_correction and not args.mesh_surface_weight:
        parser.error("--mesh-subvoxel-correction requires --mesh-surface-weight")
    if args.mesh_metric_offset and not args.mesh_surface_weight:
        parser.error("--mesh-metric-offset requires --mesh-surface-weight")
    if args.train_mesh_metric_offset_only and (
        not (
            args.mesh_metric_offset
            and args.continue_images
            and args.mesh_refined_probes
        )
        or args.train_compact_correction_only
        or args.decoder_mesh_detail_only
        or args.tune_retained_decoder
    ):
        parser.error(
            "metric-offset-only training requires one existing image-to-mesh model with refined probes"
        )
    if (
        args.mesh_compact_correction or args.mesh_compact_features
    ) and not args.mesh_surface_weight:
        parser.error("compact correction requires --mesh-surface-weight")
    if (args.mesh_compact_correction or args.mesh_compact_features) and (
        args.decoder_mesh_detail_only
        or (args.tune_retained_decoder and args.retained_mesh_head_lr_ratio is None)
    ):
        parser.error("compact correction requires a trainable mesh head")
    if args.train_compact_correction_only and (
        not args.mesh_compact_correction
        or not args.continue_images
        or not args.from_codec
        or not args.mesh_refined_probes
        or not args.deformed_probes
        or args.tune_retained_decoder
        or args.shape_basis_resume_retained is not None
        or args.learn_shape_basis
        or args.codec_adaptation_epochs
    ):
        parser.error(
            "train the compact correction from a frozen image and geometry checkpoint"
        )
    if args.mesh_refined_probes and not (
        args.mesh_surface_weight and args.uniform_probes
    ):
        parser.error(
            "--mesh-refined-probes requires the learned mesh and uniform probes"
        )
    mesh_spatial_basis = (
        tuple(args.mesh_spatial_basis) if args.mesh_spatial_basis else None
    )
    if mesh_spatial_basis is not None:
        rank, resolution = mesh_spatial_basis
        if rank < 1 or resolution < 2 or not args.mesh_refined_probes:
            parser.error(
                "mesh spatial basis requires positive rank, side >= 2 and refined probes"
            )
        if (
            args.geometry_parameter_limit is not None
            and rank * resolution**3 >= args.geometry_parameter_limit
        ):
            parser.error(
                "mesh spatial basis alone exceeds the geometry parameter limit"
            )
        if args.decoder_mesh_detail_only or (
            args.tune_retained_decoder and args.retained_mesh_head_lr_ratio is None
        ):
            parser.error("mesh spatial basis requires a trainable mesh head")
    if not 0 <= args.refined_bracket_share <= 1 or (
        args.refined_bracket_share
        and not (args.mesh_refined_probes and args.surface_brackets)
    ):
        parser.error(
            "--refined-bracket-share requires refined probes, brackets and [0, 1]"
        )
    if args.deformed_brackets and not args.refined_bracket_share:
        parser.error("--deformed-brackets requires a positive --refined-bracket-share")
    if args.mesh_normalized_brackets and not args.deformed_brackets:
        parser.error("--mesh-normalized-brackets requires --deformed-brackets")
    if args.deformed_probes and not args.mesh_refined_probes:
        parser.error("--deformed-probes requires --mesh-refined-probes")
    if args.mesh_coarse_displacement and not args.mesh_refined_probes:
        parser.error("--mesh-coarse-displacement requires refined mesh probes")
    if args.hard_iou_probes and not args.uniform_probes:
        parser.error("--hard-iou-probes requires --uniform-probes")
    if args.mesh_uniform_iou_temperature is not None and (
        not np.isfinite(args.mesh_uniform_iou_temperature)
        or args.mesh_uniform_iou_temperature <= 0
        or not args.deformed_probes
        or args.stratified_positive_probes
    ):
        parser.error(
            "--mesh-uniform-iou-temperature requires a positive distance and "
            "unstratified deformed-mesh probes"
        )
    if args.mesh_training_resolution is not None and (
        args.mesh_training_resolution < 8 or not args.mesh_refined_probes
    ):
        parser.error("--mesh-training-resolution requires refined probes and size >= 8")
    if args.mesh_training_shape and (
        min(args.mesh_training_shape) < 8 or not args.mesh_refined_probes
    ):
        parser.error("--mesh-training-shape requires refined probes and all sizes >= 8")
    if args.fixed_training_examples and (
        not args.paired_prefix or args.balance_prefix_elevation
    ):
        parser.error("--fixed-training-examples requires unbalanced paired prefixes")
    if args.mix_training_views and not args.fixed_training_examples:
        parser.error("--mix-training-views requires --fixed-training-examples")
    if args.spread_resampled_views and not (
        args.mix_training_views and args.paired_prefix
    ):
        parser.error(
            "--spread-resampled-views requires mixed views and paired prefixes"
        )
    if args.mixed_view_epoch_offset < 0 or (
        args.mixed_view_epoch_offset and not args.mix_training_views
    ):
        parser.error(
            "--mixed-view-epoch-offset requires mixed views and a nonnegative value"
        )
    if args.cover_resampled_prefixes and (
        not args.mix_training_views
        or args.spread_resampled_views
        or args.balance_prefix_elevation
    ):
        parser.error(
            "prefix coverage requires mixed training views with its own view order"
        )
    if args.cover_resampled_groups and not (
        args.cover_resampled_prefixes and args.paired_prefix
    ):
        parser.error("disjoint coverage requires covered paired training prefixes")
    if args.fixed_appearance_cache is not None and not args.mix_training_views:
        parser.error("--fixed-appearance-cache requires --mix-training-views")
    if args.base_color_view_cache is not None and (
        not args.mix_training_views or args.fixed_appearance_cache is not None
    ):
        parser.error(
            "base-color view pairs require mixed views and one appearance cache"
        )
    if args.recolored_shape_views and args.base_color_view_cache is None:
        parser.error("--recolored-shape-views requires --base-color-view-cache")
    if not np.isfinite(args.recolor_repair_weight) or args.recolor_repair_weight < 0:
        parser.error("--recolor-repair-weight requires a finite nonnegative weight")
    if args.recolor_repair_weight and not (
        args.recolored_shape_views
        and args.paired_prefix
        and args.uniform_probes
        and args.mesh_refined_probes
    ):
        parser.error(
            "recolor repair requires paired recolored views and refined probes"
        )
    if args.resample_fixed_supervision and not args.fixed_training_examples:
        parser.error("--resample-fixed-supervision requires --fixed-training-examples")
    if (
        not np.isfinite(args.view_elevation_weight)
        or args.view_elevation_weight < 0
        or (
            args.view_elevation_weight
            and (
                not args.paired_prefix
                or args.image_architecture != "pooled"
                or args.patch_only
                or args.shape_basis_only
                or args.super_grid_only
            )
        )
    ):
        parser.error(
            "--view-elevation-weight requires paired training of a pooled image encoder"
        )
    if args.adaptive_prefix and not args.paired_prefix:
        parser.error("--adaptive-prefix requires --paired-prefix")
    if args.adaptive_prefix_stratified and not (
        args.adaptive_prefix and args.uniform_probes and args.stratified_positive_probes
    ):
        parser.error(
            "stratified prefix assessment requires adaptive prefixes and stratified probes"
        )
    if (
        not np.isfinite(args.adaptive_prefix_temperature)
        or args.adaptive_prefix_temperature <= 0
    ):
        parser.error("adaptive prefix temperature must be positive and finite")
    if args.adaptive_prefix_temperature != 0.13 and not args.adaptive_prefix:
        parser.error("prefix temperature requires adaptive prefixes")
    if not 0 <= args.hard_asset_replay <= 1 or (
        args.hard_asset_replay and not args.adaptive_prefix
    ):
        parser.error("--hard-asset-replay requires an adaptive curriculum and [0, 1]")
    if (args.training_replay_schedule or args.interleave_training_replay) and (
        args.hard_asset_replay or args.detail_retention_report
    ):
        parser.error(
            "a replay schedule cannot be combined with hard replay or detail retention"
        )
    if not 0 <= args.paired_boundary_share <= 1 or (
        args.paired_boundary_share and not args.paired_prefix
    ):
        parser.error(
            "--paired-boundary-share requires paired prefixes and a fraction from zero to one"
        )
    if (
        not np.isfinite(args.view_transfer_weight)
        or args.view_transfer_weight < 0
        or (
            args.view_transfer_weight
            and not (args.paired_prefix and args.surface_brackets)
        )
    ):
        parser.error(
            "--view-transfer-weight requires paired prefixes, surface brackets and a nonnegative weight"
        )
    if args.view_transfer_on_mesh and not (
        args.view_transfer_weight and args.mesh_refined_probes
    ):
        parser.error(
            "mesh view transfer requires transfer supervision and refined probes"
        )
    if (
        not np.isfinite(args.surface_normal_weight)
        or args.surface_normal_weight < 0
        or (args.surface_normal_weight and not args.surface_brackets)
    ):
        parser.error("--surface-normal-weight requires surface brackets")
    if (
        not np.isfinite(args.mesh_surface_normal_weight)
        or args.mesh_surface_normal_weight < 0
        or (
            args.mesh_surface_normal_weight
            and not (args.surface_brackets and args.mesh_refined_probes)
        )
    ):
        parser.error(
            "mesh surface normal supervision needs brackets and refined probes"
        )
    if args.mesh_surface_gradient_scale is not None and (
        not np.isfinite(args.mesh_surface_gradient_scale)
        or args.mesh_surface_gradient_scale <= 0
        or not args.mesh_surface_normal_weight
    ):
        parser.error(
            "mesh surface gradient scale needs a positive normal weight and scale"
        )
    if args.photo_match_targets and (
        args.image_architecture != "pooled"
        or not np.isfinite(args.photo_match_weight)
        or args.photo_match_weight <= 0
    ):
        parser.error("photo matching requires the pooled encoder and a positive weight")
    if (
        not np.isfinite(args.photo_location_weight)
        or args.photo_location_weight < 0
        or (
            args.photo_location_weight
            and (not args.photo_match_targets or args.surface_map_targets)
        )
    ):
        parser.error(
            "photo location supervision requires photo-match targets and the encoder without surface lift"
        )
    canonical_targets = [
        path
        for path in (
            args.surface_map_targets,
            args.photo_match_targets,
            args.visible_ray_targets,
        )
        if path is not None
    ]
    if len({path.resolve() for path in canonical_targets}) > 1:
        parser.error("all canonical supervision must use the same surface maps")
    surface_targets = next(iter(canonical_targets), None)
    if args.frame_context and (
        args.object_frame
        or args.image_architecture != "pooled"
        or surface_targets is not None
        or args.photo_ray_interval_targets
        or args.depth_targets
    ):
        parser.error(
            "--frame-context requires pooled RGB and exclusive internal framing"
        )
    if (
        not np.isfinite(args.photo_ray_interval_weight)
        or not np.isfinite(args.photo_ray_boundary_weight)
        or not np.isfinite(args.photo_ray_thickness_weight)
        or args.photo_ray_interval_weight < 0
        or args.photo_ray_boundary_weight < 0
        or args.photo_ray_thickness_weight < 0
        or bool(
            args.photo_ray_interval_weight
            or args.photo_ray_boundary_weight
            or args.photo_ray_thickness_weight
        )
        != bool(args.photo_ray_interval_targets)
    ):
        parser.error(
            "photo ray intervals require matching targets and a positive finite weight"
        )
    if args.photo_ray_interval_targets is not None:
        if (
            surface_targets is not None
            or args.depth_targets
            or args.visible_ray_weight
            or args.ray_fusion_weight
            or not args.paired_prefix
            or args.image_architecture != "pooled"
        ):
            parser.error(
                "photo ray intervals require a paired pooled encoder without other ray targets"
            )
        with np.load(args.photo_ray_interval_targets, allow_pickle=False) as archive:
            if archive["target_format"].item() != "camera-ray-intervals-v1":
                parser.error("photo ray interval archive has an incompatible format")
            if args.photo_ray_context_high_res and "grid_size" not in archive:
                parser.error(
                    "high-resolution photo ray labels require grid size metadata"
                )
            if "grid_size" in archive:
                size = json.loads((args.dataset / "manifest.json").read_text())[
                    "image_size"
                ]
                expected_side = size // (8 if args.photo_ray_context_high_res else 16)
                if archive["grid_size"].item() != expected_side:
                    parser.error(
                        "photo ray label grid does not match the encoder stride"
                    )
        surface_targets = args.photo_ray_interval_targets
    if args.photo_ray_context and not args.photo_ray_interval_weight:
        parser.error("--photo-ray-context requires supervised photo ray intervals")
    if args.photo_ray_context_high_res and not args.photo_ray_context:
        parser.error("--photo-ray-context-high-res requires --photo-ray-context")
    if args.pretrained_rgb_backbone is not None and args.image_architecture != "pooled":
        parser.error("the pretrained RGB backbone requires the pooled encoder")
    if (args.photo_ray_boundary_weight or args.photo_ray_thickness_weight) and not (
        args.uniform_probes and args.mesh_refined_probes and args.deformed_probes
    ):
        parser.error(
            "camera ray boundary and thickness losses require probes on the deformed mesh lattice"
        )
    if (
        not np.isfinite(args.photo_ray_gap_weight)
        or args.photo_ray_gap_weight < 0
        or bool(args.photo_ray_gap_weight) != bool(args.photo_ray_gap_targets)
        or (args.photo_ray_gap_robust and not args.photo_ray_gap_targets)
        or (
            args.photo_ray_gap_visibility is not None and not args.photo_ray_gap_targets
        )
        or (
            args.photo_ray_gap_targets
            and not (
                args.uniform_probes
                and args.mesh_refined_probes
                and args.deformed_probes
                and args.paired_prefix
            )
        )
    ):
        parser.error(
            "photo ray gap supervision requires matching targets and a paired deformed mesh"
        )
    if args.visible_ray_targets and not args.visible_ray_weight:
        parser.error("--visible-ray-targets requires a positive --visible-ray-weight")
    if (
        not np.isfinite(args.visible_ray_weight)
        or args.visible_ray_weight < 0
        or (args.visible_ray_weight and surface_targets is None)
    ):
        parser.error(
            "visible-ray supervision requires cached surface maps and a nonnegative weight"
        )
    if args.mesh_visible_rays and not (
        args.visible_ray_weight and args.mesh_refined_probes
    ):
        parser.error("mesh visible rays need ray supervision and refined mesh probes")
    if args.continue_images and not args.from_codec:
        parser.error("--continue-images requires --from-codec")
    if args.bridge_from and (
        not args.native_grid
        or not args.normalize_latent
        or args.continue_images
        or args.image_architecture != "pooled"
    ):
        parser.error(
            "--bridge-from requires the normalized native grid and a pooled encoder"
        )
    if args.depth_targets and (
        args.object_frame
        or args.image_architecture != "pooled"
        or args.surface_map_targets
    ):
        parser.error("--depth-targets requires unframed inputs and the pooled encoder")
    if (
        args.view_fusion
        or args.patch_refinement
        or args.confidence_fusion
        or args.surface_map_targets
        or args.detail_image_projection
    ) and args.image_architecture != "pooled":
        parser.error("residual refinement requires the pooled encoder")
    if not np.isfinite(args.gate_weight) or args.gate_weight < 0:
        parser.error("--gate-weight must be finite and nonnegative")
    if not np.isfinite(args.gate_sharpness) or args.gate_sharpness <= 0:
        parser.error("--gate-sharpness must be finite and positive")
    if not 0 <= args.paired_secondary_gate_weight <= 1 or (
        args.paired_secondary_gate_weight
        and not (args.paired_prefix and args.gate_weight)
    ):
        parser.error(
            "secondary gate weight requires paired prefixes and gate supervision"
        )
    if args.gate_on_uniform_probes and not (args.uniform_probes and args.gate_weight):
        parser.error("--gate-on-uniform-probes requires uniform probes and gate loss")
    if args.gate_relative_volume and not args.gate_on_uniform_probes:
        parser.error("--gate-relative-volume requires --gate-on-uniform-probes")
    if args.gate_incorrect_only and not args.gate_on_uniform_probes:
        parser.error("--gate-incorrect-only requires --gate-on-uniform-probes")
    if args.gate_linear_wrong_gradient and not args.gate_on_uniform_probes:
        parser.error("--gate-linear-wrong-gradient requires --gate-on-uniform-probes")
    occupancy_margin_weights = (
        args.excess_occupancy_weight,
        args.missing_occupancy_weight,
    )
    if any(
        not np.isfinite(weight) or weight < 0 for weight in occupancy_margin_weights
    ):
        parser.error("occupancy margin weights must be finite and nonnegative")
    if any(occupancy_margin_weights) and not (
        args.uniform_probes and args.mesh_refined_probes and args.deformed_probes
    ):
        parser.error("occupancy margin weights require deformed mesh uniform probes")
    if args.stratified_positive_probes and not (
        args.uniform_probes
        and 0 < args.stratified_positive_probes < args.uniform_probe_count
    ):
        parser.error(
            "stratified probes require uniform probes and both sampling groups"
        )
    if (
        args.stratified_interior_probes is not None
        and not args.stratified_positive_probes
    ):
        parser.error("interior probes require stratified positive sampling")
    if not np.isfinite(args.latent_weight) or args.latent_weight < 0:
        parser.error("--latent-weight must be finite and nonnegative")
    if args.optimized_latent_targets and not args.from_codec:
        parser.error("optimized latent targets require their source --from-codec")
    if args.shape_basis_rank < 0 or (
        args.shape_basis_rank
        and (
            not (args.continue_images or args.bridge_from)
            or args.image_architecture != "pooled"
        )
    ):
        parser.error("--shape-basis-rank requires continued pooled image training")
    if args.shape_basis_additions and (
        not args.continue_images
        or not args.shape_basis_rank
        or not args.optimized_latent_targets
    ):
        parser.error(
            "--shape-basis-additions requires continued image training, a rank and optimized latent targets"
        )
    if not np.isfinite(args.shape_basis_coefficient_weight) or (
        args.shape_basis_coefficient_weight < 0
        or (
            args.shape_basis_coefficient_weight
            and (
                not args.shape_basis_additions
                or not args.paired_prefix
                or args.fine_image_grid
            )
        )
    ):
        parser.error(
            "shape-basis coefficient supervision requires a nonnegative weight, additions, and paired latent codes"
        )
    if (
        not np.isfinite(args.shape_basis_training_gain)
        or args.shape_basis_training_gain <= 0
        or (
            args.shape_basis_training_gain != 1
            and not args.shape_basis_coefficient_weight
        )
    ):
        parser.error(
            "shape-basis training gain requires a positive value and coefficient supervision"
        )
    if (args.shape_basis_resume_retained is None) != (
        args.optimized_latent_source is None
    ) or (
        args.shape_basis_resume_retained is not None
        and (
            not args.shape_basis_coefficient_weight
            or not 0 <= args.shape_basis_resume_retained < args.shape_basis_rank
            or args.bridge_from
        )
    ):
        parser.error(
            "resuming basis supervision requires a retained rank and the original optimized-latent source"
        )
    if args.shape_basis_refinement and args.shape_basis_resume_retained is None:
        parser.error("basis refinement requires a continued supervised basis")
    if args.shape_basis_expand_resumed and args.shape_basis_resume_retained is None:
        parser.error("expanding a continued basis requires the original retained rank")
    if args.shape_basis_only and (
        not args.shape_basis_rank
        or args.tune_decoder
        or args.patch_only
        or args.photo_match_targets
        or args.depth_targets
        or args.surface_map_targets
    ):
        parser.error(
            "--shape-basis-only requires a shape basis without decoder tuning or auxiliary heads"
        )
    if args.learn_shape_basis and (
        not args.shape_basis_rank or args.patch_only or args.super_grid_only
    ):
        parser.error("--learn-shape-basis requires an unfrozen shape basis")
    if (
        not np.isfinite(args.optimized_field_weight)
        or args.optimized_field_weight < 0
        or (
            args.optimized_field_weight
            and not (args.optimized_latent_targets and args.uniform_probes)
        )
    ):
        parser.error(
            "--optimized-field-weight requires fitted latents and exact probes"
        )
    if not np.isfinite(args.local_volume_weight) or args.local_volume_weight < 0:
        parser.error("--local-volume-weight must be finite and nonnegative")
    if (
        not np.isfinite(args.optimized_mesh_weight)
        or args.optimized_mesh_weight < 0
        or (
            args.optimized_mesh_weight
            and not (
                args.optimized_latent_targets
                and args.uniform_probes
                and args.mesh_surface_weight
                and args.mesh_refined_probes
                and args.deformed_probes
            )
        )
    ):
        parser.error(
            "--optimized-mesh-weight requires fitted latents, exact probes, and a deformable mesh head"
        )
    if (
        not np.isfinite(args.coarse_probe_mass_weight)
        or args.coarse_probe_mass_weight < 0
    ):
        parser.error("--coarse-probe-mass-weight must be finite and nonnegative")
    if args.coarse_probe_mass_weight and args.uniform_probes is None:
        parser.error("--coarse-probe-mass-weight requires uniform geometry probes")
    if not np.isfinite(args.orthographic_weight) or args.orthographic_weight < 0:
        parser.error("--orthographic-weight must be finite and nonnegative")
    if (
        not np.isfinite(args.occupancy_distribution_weight)
        or args.occupancy_distribution_weight < 0
    ):
        parser.error("--occupancy-distribution-weight must be finite and nonnegative")
    if args.mesh_orthographic_targets and (
        not args.mesh_refined_probes
        or not np.isfinite(args.mesh_orthographic_weight)
        or args.mesh_orthographic_weight < 0
        or not (
            args.mesh_orthographic_weight
            or args.mesh_thin_interior_weight
            or (args.mesh_interval_boundary_weight and not args.mesh_full_ray_targets)
        )
    ):
        parser.error(
            "mesh orthographic supervision needs refined probes and positive weight"
        )
    if (
        not np.isfinite(args.mesh_interval_boundary_weight)
        or args.mesh_interval_boundary_weight < 0
        or (
            args.mesh_interval_boundary_weight
            and not (args.mesh_full_ray_targets or args.mesh_orthographic_targets)
        )
    ):
        parser.error("mesh interval boundary loss needs cached ray interval targets")
    if args.mesh_ray_profile_balance_sides and not args.mesh_paired_ray_profiles:
        parser.error("balanced ray loss requires paired profiles")
    if args.mesh_paired_ray_profiles and not args.mesh_full_ray_targets:
        parser.error("paired ray profiles need the matching full-ray archive")
    if args.mesh_full_ray_targets and not (
        args.mesh_refined_probes and args.mesh_interval_boundary_weight
    ):
        parser.error(
            "full ray intervals need refined probes and positive boundary supervision"
        )
    if (
        not np.isfinite(args.mesh_thin_interior_weight)
        or args.mesh_thin_interior_weight < 0
        or (args.mesh_thin_interior_weight and not args.mesh_orthographic_targets)
    ):
        parser.error(
            "thin interior supervision needs orthographic targets and nonnegative weight"
        )
    if args.mesh_thin_brackets and not args.mesh_thin_interior_weight:
        parser.error("thin brackets need positive thin interior supervision")
    if args.patch_depth < 1 or (args.patch_depth != 1 and not args.patch_refinement):
        parser.error("--patch-depth requires positive depth and patch refinement")
    if args.patch_view_context and not args.patch_refinement:
        parser.error("--patch-view-context requires --patch-refinement")
    if args.patch_photo_context and not (
        args.patch_refinement
        and args.photo_ray_context
        and args.photo_ray_context_high_res
        and args.image_architecture == "pooled"
        and not args.patch_only
    ):
        parser.error(
            "--patch-photo-context requires jointly trained pooled ray patches"
        )
    if (
        not np.isfinite(args.patch_correspondence_weight)
        or args.patch_correspondence_weight < 0
        or (
            args.patch_correspondence_weight
            and not (
                args.patch_photo_context
                and args.photo_ray_interval_targets
                and args.paired_prefix
                and not args.train_mesh_metric_offset_only
            )
        )
    ):
        parser.error(
            "patch correspondence requires trainable photo patches and paired ray labels"
        )
    if not 0 <= args.patch_correspondence_full_image_share <= 1 or (
        args.patch_correspondence_full_image_share
        and not args.patch_correspondence_weight
    ):
        parser.error(
            "full-image share requires patch correspondence and a fraction from 0 to 1"
        )
    if not 0 <= args.photo_background_negative_share <= 1 or (
        args.photo_background_negative_share
        and not (
            args.photo_ray_interval_targets
            and args.uniform_probes
            and args.uniform_probe_weight
            and args.paired_prefix
            and not args.stratified_positive_probes
        )
    ):
        parser.error(
            "background emphasis requires paired uniform probes and ray labels"
        )
    if (
        not np.isfinite(args.patch_field_residual_weight)
        or args.patch_field_residual_weight < 0
        or (
            args.patch_field_residual_weight
            and not (
                args.patch_photo_context
                and args.super_grid
                and args.continue_images
                and args.tune_decoder
                and args.uniform_probes
                and args.paired_prefix
                and not (
                    args.fine_image_grid
                    or args.patch_at_output
                    or args.train_mesh_metric_offset_only
                )
            )
        )
    ):
        parser.error(
            "patch field residual requires a continued coarse patch model and uniform probes"
        )
    if args.patch_at_output and not (
        args.patch_refinement and args.native_grid and args.continue_images
    ):
        parser.error(
            "--patch-at-output requires patch refinement and a continued native encoder"
        )
    if args.patch_only and (
        not (args.patch_refinement and args.continue_images)
        or args.tune_decoder
        or args.photo_match_targets
        or args.depth_targets
        or args.surface_map_targets
    ):
        parser.error(
            "--patch-only requires a continued patch encoder without auxiliary heads or decoder tuning"
        )
    if (
        not np.isfinite(args.view_depth_weight)
        or args.view_depth_weight < 0
        or (args.view_depth_weight and not args.photo_match_targets)
    ):
        parser.error("--view-depth-weight requires the canonical photo surface targets")
    if (
        not np.isfinite(args.ray_fusion_weight)
        or args.ray_fusion_weight < 0
        or (
            args.ray_fusion_weight
            and not (
                args.image_architecture == "pooled"
                and args.paired_prefix
                and args.photo_match_targets
            )
        )
    ):
        parser.error(
            "--ray-fusion-weight requires pooled paired-image training and canonical surface targets"
        )
    if args.ray_patch_input and not args.ray_fusion_weight:
        parser.error("--ray-patch-input requires --ray-fusion-weight")
    if not np.isfinite(args.mass_weight) or args.mass_weight < 0:
        parser.error("--mass-weight must be finite and nonnegative")
    if not np.isfinite(args.image_lr) or args.image_lr <= 0:
        parser.error("--image-lr must be finite and positive")
    if not np.isfinite(args.decoder_lr_ratio) or args.decoder_lr_ratio <= 0:
        parser.error("--decoder-lr-ratio must be finite and positive")
    if args.decoder_lr_ratio != 0.15 and not args.tune_decoder:
        parser.error("--decoder-lr-ratio requires --tune-decoder")
    if not np.isfinite(args.surface_weight) or args.surface_weight < 0:
        parser.error("--surface-weight must be finite and nonnegative")
    if (
        args.uniform_probe_count < 1
        or not np.isfinite(args.uniform_probe_weight)
        or args.uniform_probe_weight <= 0
    ):
        parser.error("uniform probe count and weight must be positive")
    if (
        not np.isfinite(args.local_occupied_weight)
        or args.local_occupied_weight < 0
        or (args.local_occupied_weight and not args.uniform_probes)
    ):
        parser.error("--local-occupied-weight requires exact uniform probes")
    if (
        not np.isfinite(args.hard_empty_weight)
        or args.hard_empty_weight < 0
        or (args.hard_empty_weight and not args.uniform_probes)
    ):
        parser.error("--hard-empty-weight requires exact uniform probes")
    if (
        not np.isfinite(args.hard_empty_margin)
        or not 0 <= args.hard_empty_margin <= 1
        or (args.hard_empty_margin and not args.hard_empty_weight)
    ):
        parser.error(
            "--hard-empty-margin requires a positive loss weight and a margin in [0, 1]"
        )
    if not 0 <= args.short_prefix_share <= 1 or (
        args.short_prefix_share and not args.adaptive_prefix
    ):
        parser.error("--short-prefix-share requires an adaptive curriculum and [0, 1]")
    if tuple(args.short_prefix_counts) != (1, 2) and not args.short_prefix_share:
        parser.error("--short-prefix-counts requires reserved short-prefix slots")
    if args.balance_prefix_elevation and not args.paired_prefix:
        parser.error("--balance-prefix-elevation requires paired prefixes")
    if (
        not np.isfinite(args.view_evidence_weight)
        or args.view_evidence_weight < 0
        or (
            args.view_evidence_weight
            and not (args.uniform_probes and args.paired_prefix)
        )
    ):
        parser.error(
            "view evidence requires paired prefixes, exact uniform probes and a nonnegative weight"
        )
    if not np.isfinite(args.bracket_weight) or args.bracket_weight <= 0:
        parser.error("--bracket-weight must be finite and positive")
    if (
        not np.isfinite(args.short_view_teacher_weight)
        or args.short_view_teacher_weight < 0
        or bool(args.short_view_teacher) != bool(args.short_view_teacher_weight)
        or (
            args.short_view_teacher
            and not (
                args.continue_images and args.paired_prefix and args.uniform_probes
            )
        )
    ):
        parser.error(
            "short-view supervision requires a teacher, positive weight, continued image training and paired uniform probes"
        )
    if args.super_grid_only and (
        not (args.super_grid and args.continue_images and args.from_codec)
        or args.tune_decoder
        or args.patch_only
        or args.shape_basis_only
        or args.photo_match_targets
        or args.depth_targets
        or args.surface_map_targets
        or args.codec_adaptation_epochs
    ):
        parser.error(
            "--super-grid-only requires continued super-grid training without auxiliary heads or other tuning"
        )
    freeze_base = args.patch_only or args.shape_basis_only or args.super_grid_only
    if args.fine_image_token_side is not None and not args.fine_image_grid:
        parser.error("--fine-image-token-side requires --fine-image-grid")
    if args.fine_image_grid and (
        not (args.super_grid and args.continue_images and args.tune_decoder)
        or args.native_grid
        or args.image_architecture != "pooled"
        or args.optimized_latent_targets
        or freeze_base
    ):
        parser.error(
            "--fine-image-grid requires joint continuation of a pooled super-grid model"
        )
    if args.detail_grid and not (args.tune_decoder or freeze_base):
        parser.error(
            "--detail-grid requires decoder tuning or training a residual alone"
        )
    if args.fine_encoder and not args.detail_grid:
        parser.error("--fine-encoder requires --detail-grid")
    if args.super_grid and not args.fine_encoder:
        parser.error("--super-grid requires --fine-encoder")
    if args.native_grid and (args.detail_grid or not args.from_codec):
        parser.error("--native-grid requires a pretrained native codec")
    if args.codec_adaptation_epochs < 0 or (
        args.codec_adaptation_epochs and not args.fine_encoder
    ):
        parser.error("--codec-adaptation-epochs requires --fine-encoder")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    cfg = ModelConfig(image_size=manifest["image_size"])
    with np.load(args.anchors, allow_pickle=False) as anchors:
        side = round(len(anchors["points"]) ** (1 / 3))
        axis = np.linspace(-1, 1, side)
        grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
        if side % (8 if args.detail_grid else 4) or not np.allclose(
            anchors["points"], grid.reshape(-1, 3)
        ):
            raise ValueError("geometry codec requires the regular XYZ anchor grid")
        if args.super_grid and side != 128:
            raise ValueError("the super grid requires 128³ anchor labels")
        if args.native_grid and side != 128:
            raise ValueError("the native grid requires 128³ anchor labels")
        labels = dict(zip(anchors["digests"].tolist(), anchors["occupied"]))
    by_split = {
        split: [row for row in manifest["assets"] if row["split"] == split]
        for split in ("train", "val")
    }
    volumes = {
        split: TensorDataset(
            torch.from_numpy(np.stack([labels[row["digest"]] for row in rows]))
            .reshape(-1, 1, *(side,) * 3)
            .float()
        )
        for split, rows in by_split.items()
    }
    source = (
        torch.load(args.from_codec, map_location="cpu", weights_only=True)
        if args.from_codec
        else None
    )
    if args.fixed_training_examples and (source or {}).get(
        "resample_fixed_supervision"
    ):
        args.resample_fixed_supervision = True
    previous_context_depth = (source or {}).get("decoder_context_depth", 0)
    previous_fine_grid = (source or {}).get("fine_image_grid", False)
    patch_field = bool(args.patch_field_residual_weight)
    previous_patch_side = checkpoint_patch_field_side(source or {})
    patch_field_side = (
        (args.patch_field_phase_side or previous_patch_side or 4) if patch_field else 0
    )
    if (previous_patch_side and patch_field_side != previous_patch_side) or (
        args.patch_field_phase_side and not patch_field
    ):
        parser.error(
            "the patch field side must match a continued field or enable its loss"
        )
    if (
        args.patch_field_fine_queries
        and patch_field_side != 8
        or previous_patch_side
        and bool((source or {}).get("patch_field_fine_queries"))
        != args.patch_field_fine_queries
    ):
        parser.error(
            "a new fine-query field starts from the base model at phase side eight"
        )
    if (
        not np.isfinite(args.patch_field_fine_correspondence_weight)
        or args.patch_field_fine_correspondence_weight < 0
        or args.patch_field_fine_correspondence_weight
        and not (args.patch_field_fine_queries and args.patch_correspondence_weight)
    ):
        parser.error("fine correspondence requires fine queries and photo patch labels")
    previous_token_side = (source or {}).get("fine_image_token_side", 8)
    fine_image_token_side = args.fine_image_token_side or previous_token_side
    if previous_fine_grid and not args.fine_image_grid:
        parser.error("continuation must retain the trained image detail grid")
    context_depth = (
        previous_context_depth
        if args.decoder_context_depth is None
        else args.decoder_context_depth
    )
    if context_depth < 0 or (
        context_depth
        and (not (args.detail_grid or args.native_grid) or not args.tune_decoder)
    ):
        parser.error("decoder context requires a tuned detail or native grid")
    if previous_context_depth and previous_context_depth != context_depth:
        parser.error("continuation must retain the trained decoder context depth")
    mesh_resolution = args.mesh_training_resolution or (source or {}).get(
        "mesh_training_resolution"
    )
    if args.mesh_training_shape:
        mesh_resolution = tuple(args.mesh_training_shape)
    reference_compact_mesh = bool((source or {}).get("mesh_compact_bounds"))
    reference_thin_axis_bounds = bool((source or {}).get("mesh_thin_axis_bounds"))
    thin_axis_bounds = args.mesh_thin_axis_bounds or reference_thin_axis_bounds
    compact_mesh = (
        args.mesh_compact_bounds or reference_compact_mesh or thin_axis_bounds
    )
    previous_mesh_detail = (source or {}).get("decoder_mesh_detail", False)
    decoder_mesh_detail = args.decoder_mesh_detail or previous_mesh_detail
    previous_mesh_detail_context = (source or {}).get(
        "decoder_mesh_detail_context", False
    )
    decoder_mesh_detail_context = (
        args.decoder_mesh_detail_context or previous_mesh_detail_context
    )
    previous_mesh_detail_coarse_depth = (source or {}).get(
        "decoder_mesh_detail_coarse_depth", 0
    )
    previous_mesh_detail_fine_z = (source or {}).get(
        "decoder_mesh_detail_fine_z", False
    )
    mesh_detail_fine_z = args.decoder_mesh_detail_fine_z or previous_mesh_detail_fine_z
    previous_mesh_detail_fine_side = (source or {}).get(
        "decoder_mesh_detail_fine_side", 0
    )
    mesh_detail_fine_side = args.decoder_mesh_detail_fine_side
    if mesh_detail_fine_side is None:
        mesh_detail_fine_side = previous_mesh_detail_fine_side
    if previous_mesh_detail_fine_side and (
        previous_mesh_detail_fine_side != mesh_detail_fine_side
    ):
        parser.error("continuation must retain the trained cubic phase grid")
    if mesh_detail_fine_side and (mesh_detail_fine_side <= 4 or mesh_detail_fine_z):
        parser.error("cubic fine detail requires a larger phase grid without fine-Z")
    previous_mesh_detail_fine_context = (source or {}).get(
        "decoder_mesh_detail_fine_context", False
    )
    mesh_detail_fine_context = (
        args.decoder_mesh_detail_fine_context or previous_mesh_detail_fine_context
    )
    if mesh_detail_fine_context and not mesh_detail_fine_side:
        parser.error("fine context requires the cubic mesh detail decoder")
    previous_fine_context_depth = (source or {}).get(
        "decoder_mesh_detail_fine_context_depth", 0
    )
    fine_context_depth = args.decoder_mesh_detail_fine_context_depth
    if fine_context_depth is None:
        fine_context_depth = previous_fine_context_depth
    if fine_context_depth < 0 or (fine_context_depth and not mesh_detail_fine_context):
        parser.error("fine context depth requires the fine context branch")
    if (
        previous_fine_context_depth
        and fine_context_depth != previous_fine_context_depth
    ):
        parser.error("continuation must retain the trained fine context depth")
    previous_mesh_detail_local_depth = (source or {}).get(
        "decoder_mesh_detail_local_depth", 0
    )
    mesh_detail_local_depth = args.decoder_mesh_detail_local_depth
    if mesh_detail_local_depth is None:
        mesh_detail_local_depth = previous_mesh_detail_local_depth
    if mesh_detail_local_depth < 0 or (
        previous_mesh_detail_local_depth
        and previous_mesh_detail_local_depth != mesh_detail_local_depth
    ):
        parser.error("continuation must retain the trained mesh detail local depth")
    mesh_detail_coarse_depth = args.decoder_mesh_detail_coarse_depth
    if mesh_detail_coarse_depth is None:
        mesh_detail_coarse_depth = previous_mesh_detail_coarse_depth
    if mesh_detail_coarse_depth < 0 or (
        previous_mesh_detail_coarse_depth
        and previous_mesh_detail_coarse_depth != mesh_detail_coarse_depth
    ):
        parser.error("continuation must retain the trained nonnegative coarse depth")
    if (
        decoder_mesh_detail_context
        or mesh_detail_coarse_depth
        or mesh_detail_fine_z
        or mesh_detail_local_depth
        or mesh_detail_fine_side
    ) and not decoder_mesh_detail:
        parser.error("mesh detail context requires a mesh detail decoder")
    if decoder_mesh_detail and not (
        args.native_grid and args.tune_decoder and args.mesh_refined_probes
    ):
        parser.error(
            "decoder mesh detail requires a tuned native grid and refined probes"
        )
    mesh_compact_features = args.mesh_compact_features or (source or {}).get(
        "decoder_mesh_compact_features", False
    )
    compact_decoder_context = args.compact_decoder_context or (source or {}).get(
        "compact_decoder_context", False
    )
    if compact_decoder_context and (
        args.native_grid
        or not args.super_grid
        or not (
            args.mesh_compact_correction
            or (source or {}).get("compact_decoder_context")
        )
    ):
        parser.error(
            "compact decoder context needs a super grid and a compact correction"
        )
    if mesh_compact_features and not (decoder_mesh_detail or compact_decoder_context):
        parser.error("compact mesh features require native decoder mesh detail")
    mesh_compact_features = mesh_compact_features or compact_decoder_context
    if args.decoder_mesh_detail_only and not (
        decoder_mesh_detail and args.continue_images
    ):
        parser.error(
            "decoder mesh detail only requires an existing image model and mesh detail"
        )
    if args.tune_retained_decoder and (
        args.decoder_mesh_detail_only
        or not previous_mesh_detail
        or not args.continue_images
        or not args.detail_retention_report
    ):
        parser.error(
            "retained decoder tuning requires an existing detail model and a retention report"
        )
    if (
        args.detail_retention_report
        and compact_mesh
        and (not args.detail_retention_band or not args.surface_brackets)
    ):
        parser.error(
            "compact mesh retention needs a surface band and world-space brackets"
        )
    if args.retained_mesh_head_lr_ratio is not None and (
        not args.tune_retained_decoder
        or not args.detail_retention_band
        or not args.surface_brackets
        or not np.isfinite(args.retained_mesh_head_lr_ratio)
        or args.retained_mesh_head_lr_ratio <= 0
    ):
        parser.error(
            "retained mesh-head tuning needs a surface band and bracket points"
        )
    if args.retained_image_projection_lr_ratio is not None and (
        not args.tune_retained_decoder
        or args.image_architecture != "pooled"
        or not np.isfinite(args.retained_image_projection_lr_ratio)
        or args.retained_image_projection_lr_ratio <= 0
    ):
        parser.error(
            "retained image projection tuning needs a pooled encoder and positive ratio"
        )
    if args.retained_image_detail_lr_ratio is not None and (
        not args.tune_retained_decoder
        or args.image_architecture != "pooled"
        or not args.detail_image_projection
        or not np.isfinite(args.retained_image_detail_lr_ratio)
        or args.retained_image_detail_lr_ratio <= 0
    ):
        parser.error("retained image detail tuning needs a spatial image projection")
    if args.retained_image_features_lr_ratio is not None and (
        not args.tune_retained_decoder
        or args.image_architecture != "pooled"
        or not np.isfinite(args.retained_image_features_lr_ratio)
        or args.retained_image_features_lr_ratio <= 0
    ):
        parser.error(
            "retained image feature tuning needs a pooled encoder and positive ratio"
        )
    if args.detail_retention_report and not (
        (args.decoder_mesh_detail_only or args.tune_retained_decoder)
        and args.fixed_training_examples
        and not args.mix_training_views
        and args.paired_prefix
        and args.batch_size == 1
        and not args.hard_asset_replay
        and args.uniform_probes
    ):
        parser.error(
            "detail retention requires single-item fixed-photo mesh detail training"
        )
    if args.detail_retention_paired_probes and not args.detail_retention_report:
        parser.error("paired retention needs a two-density mesh report")
    if (
        args.detail_retention_fallback_checkpoint
        or args.detail_retention_fallback_report
    ):
        if not (
            args.detail_retention_fallback_checkpoint
            and len(args.detail_retention_fallback_checkpoint)
            == len(args.detail_retention_fallback_report)
            and args.tune_retained_decoder
        ):
            parser.error(
                "fallback retention needs decoder tuning, a checkpoint, and its report"
            )
    if args.detail_retention_band is not None and not (
        args.detail_retention_report
        and np.isfinite(args.detail_retention_band)
        and args.detail_retention_band > 0
    ):
        parser.error(
            "a retention band requires a retention report and a positive finite width"
        )
    if args.detail_retention_guard_margin is not None and not (
        args.detail_retention_report
        and np.isfinite(args.detail_retention_guard_margin)
        and args.detail_retention_guard_margin > 0
    ):
        parser.error("a retention guard needs a report and a positive finite margin")
    if (
        args.detail_retention_all_guard_prefixes
        or args.detail_retention_guard_hard_single
    ) and not args.detail_retention_guard_margin:
        parser.error("pinning near-threshold prefixes requires a guard margin")
    if (
        not np.isfinite(args.detail_retention_sign_weight)
        or args.detail_retention_sign_weight < 0
        or (
            args.detail_retention_sign_weight
            and not (
                args.tune_retained_decoder
                and args.detail_retention_guard_margin
                and args.detail_retention_band
                and args.surface_brackets
            )
        )
    ):
        parser.error(
            "retention sign supervision needs guarded decoder tuning and surface points"
        )
    if (
        not np.isfinite(args.detail_retention_truth_weight)
        or args.detail_retention_truth_weight < 0
        or (
            args.detail_retention_truth_weight
            and not (
                args.tune_retained_decoder
                and args.detail_retention_guard_margin
                and args.detail_retention_band
                and args.stratified_positive_probes
            )
        )
    ):
        parser.error(
            "retention truth supervision needs guarded tuning and stratified probes"
        )
    if (
        not np.isfinite(args.detail_retention_surface_weight)
        or args.detail_retention_surface_weight < 0
        or (
            args.detail_retention_surface_weight
            and not (
                args.tune_retained_decoder
                and args.detail_retention_band
                and args.surface_brackets
            )
        )
    ):
        parser.error("retention surface supervision needs decoder tuning and brackets")
    if (
        not np.isfinite(args.mesh_probe_error_weight)
        or args.mesh_probe_error_weight < 0
    ):
        parser.error("mesh probe error weight must be nonnegative and finite")
    if args.mesh_probe_error_weight and not (
        args.detail_retention_report
        and args.deformed_probes
        and args.stratified_positive_probes
    ):
        parser.error(
            "mesh probe error loss requires retention and stratified deformed probes"
        )
    if args.mesh_probe_error_by_volume and not args.mesh_probe_error_weight:
        parser.error("volume weighting requires the mesh probe error loss")
    if (
        not np.isfinite(args.mesh_probe_lovasz_weight)
        or args.mesh_probe_lovasz_weight < 0
        or (
            args.mesh_probe_lovasz_weight
            and not (
                args.detail_retention_report
                and args.mesh_refined_probes
                and args.deformed_probes
                and args.stratified_positive_probes
            )
        )
    ):
        parser.error("mesh Lovász loss needs stratified deformed probes and retention")
    if not np.isfinite(args.detail_retention_fallback_replay_weight) or (
        args.detail_retention_fallback_replay_weight < 0
        or (
            args.detail_retention_fallback_replay_weight
            and not (
                args.detail_retention_fallback_checkpoint
                and args.detail_retention_band
                and args.mesh_error_replay
            )
        )
    ):
        parser.error(
            "fallback replay needs a fallback teacher, retention band and mesh probes"
        )
    if (
        not np.isfinite(args.mesh_error_replay_weight)
        or args.mesh_error_replay_weight < 0
        or bool(args.mesh_error_replay_weight) != bool(args.mesh_error_replay)
        or (
            args.mesh_error_replay
            and not (
                args.paired_prefix
                and args.mesh_refined_probes
                and args.deformed_probes
                and args.uniform_probes
            )
        )
    ):
        parser.error(
            "mesh error replay requires a positive weight, paired views, and deformed mesh probes"
        )
    if args.mesh_error_replay_margin_distance is not None and not (
        args.mesh_error_replay
        and np.isfinite(args.mesh_error_replay_margin_distance)
        and args.mesh_error_replay_margin_distance > 0
    ):
        parser.error(
            "a physical replay margin needs a positive distance and mesh error replay"
        )
    if args.mesh_error_replay_exterior_priority is not None and not (
        args.mesh_error_replay
        and args.mesh_error_replay_margin_distance is None
        and np.isfinite(args.mesh_error_replay_exterior_priority)
        and args.mesh_error_replay_exterior_priority > 0
    ):
        parser.error(
            "exterior replay priority needs a positive distance with sign replay"
        )
    if args.mesh_probe_distance_temperature is not None and (
        not args.deformed_probes
        or not args.mesh_refined_probes
        or not args.stratified_positive_probes
        or not np.isfinite(args.mesh_probe_distance_temperature)
        or args.mesh_probe_distance_temperature <= 0
    ):
        parser.error(
            "mesh probe distance temperature requires stratified refined probes"
        )
    if decoder_mesh_detail and mesh_resolution is None:
        mesh_resolution = 256
    if mesh_detail_fine_z and (
        not isinstance(mesh_resolution, (tuple, list))
        or tuple(mesh_resolution) != (256, 256, 512)
    ):
        parser.error("fine-Z mesh detail requires --mesh-training-shape 256 256 512")
    if mesh_detail_fine_side:
        expected_side = 64 * mesh_detail_fine_side
        requested_shape = (
            (mesh_resolution,) * 3
            if isinstance(mesh_resolution, int)
            else tuple(mesh_resolution or ())
        )
        continuing_export_grid = (
            previous_mesh_detail_fine_side
            and mesh_resolution == source.get("mesh_training_resolution")
            and len(requested_shape) == 3
            and len(set(requested_shape)) == 1
        )
        if requested_shape != (expected_side,) * 3 and not continuing_export_grid:
            parser.error(f"cubic fine detail requires a {expected_side}³ mesh grid")
    if compact_mesh and not args.mesh_refined_probes:
        parser.error("compact mesh bounds require refined mesh probes")
    if mesh_resolution is not None and not args.mesh_refined_probes:
        parser.error("continuing a resampled mesh head requires refined probes")
    if args.mesh_grid_target_resolution is not None and (
        not args.mesh_grid_boundary_targets or args.mesh_grid_target_resolution < 2
    ):
        parser.error(
            "a target resolution needs a boundary archive and at least two sites per axis"
        )
    mesh_target_resolution = args.mesh_grid_target_resolution or mesh_resolution
    if args.mesh_grid_boundary_targets and (
        mesh_target_resolution is None
        or not args.mesh_refined_probes
        or not np.isfinite(args.mesh_grid_boundary_weight)
        or args.mesh_grid_boundary_weight <= 0
    ):
        parser.error(
            "mesh grid boundary supervision needs a target resolution, refined probes and positive weight"
        )
    if args.mesh_grid_boundary_samples < 0 or (
        args.mesh_grid_boundary_samples and not args.mesh_grid_boundary_targets
    ):
        parser.error("mesh boundary subsampling requires grid targets")
    if args.mesh_grid_spatial_bins < 0 or (
        args.mesh_grid_spatial_bins and not args.mesh_grid_boundary_samples
    ):
        parser.error("spatial mesh boundary sampling requires a corner sample budget")
    if args.mesh_grid_hard_sites and not args.mesh_grid_boundary_samples:
        parser.error("hard-site boundary sampling requires a corner sample budget")
    if args.mesh_grid_hard_by_view and not args.mesh_grid_hard_sites:
        parser.error(
            "view-specific corner sampling requires recorded per-view hard sites"
        )
    if args.mesh_grid_gradient_scale is not None and (
        not args.mesh_grid_boundary_targets
        or not np.isfinite(args.mesh_grid_gradient_scale)
        or args.mesh_grid_gradient_scale <= 0
    ):
        parser.error("mesh grid gradient scaling needs grid targets and positive scale")
    if args.mesh_grid_sdf_logit_scale is not None and (
        not args.mesh_grid_boundary_targets
        or args.mesh_grid_gradient_scale is not None
        or not np.isfinite(args.mesh_grid_sdf_logit_scale)
        or args.mesh_grid_sdf_logit_scale <= 0
    ):
        parser.error("mesh grid SDF regression needs grid targets and a positive scale")
    if (
        not np.isfinite(args.mesh_grid_local_iou_weight)
        or args.mesh_grid_local_iou_weight < 0
        or (args.mesh_grid_local_iou_weight and not args.mesh_grid_boundary_targets)
    ):
        parser.error("mesh grid local IoU needs grid targets and nonnegative weight")
    if (
        not np.isfinite(args.mesh_grid_wrong_sign_weight)
        or args.mesh_grid_wrong_sign_weight < 0
        or not np.isfinite(args.mesh_grid_wrong_sign_linear_weight)
        or args.mesh_grid_wrong_sign_linear_weight < 0
        or (
            (
                args.mesh_grid_wrong_sign_weight
                or args.mesh_grid_wrong_sign_linear_weight
            )
            and not args.mesh_grid_boundary_targets
        )
    ):
        parser.error("mesh grid wrong-sign supervision needs grid targets")
    mesh_head = mesh_head_from_checkpoint(
        source or {},
        subvoxel_correction=args.mesh_subvoxel_correction,
        coarse_displacement=args.mesh_coarse_displacement,
        thin_axis_bounds=thin_axis_bounds,
        metric_offset=args.mesh_metric_offset,
        compact_correction=args.mesh_compact_correction,
        compact_features=mesh_compact_features,
        compact_feature_channels=8 if compact_decoder_context else None,
        spatial_basis=mesh_spatial_basis,
    )
    if args.mesh_surface_weight:
        if mesh_head is None:
            mesh_head = TetrahedralMeshHead(
                args.mesh_subvoxel_correction,
                coarse_displacement=args.mesh_coarse_displacement,
                thin_axis_bounds=thin_axis_bounds,
                metric_offset=args.mesh_metric_offset,
                compact_correction=args.mesh_compact_correction,
                compact_features=mesh_compact_features,
                compact_feature_channels=8 if compact_decoder_context else 24,
                spatial_basis=mesh_spatial_basis,
            )
        mesh_head = mesh_head.to(device)
    elif mesh_head is not None:
        parser.error("continue a learned mesh checkpoint with --mesh-surface-weight")
    if source is not None and source.get("native_grid", False) != args.native_grid:
        raise ValueError("the native codec option must match the source checkpoint")
    codec = (
        NativeShapeCodec(
            source.get("native_latent_side", 8),
            context_depth,
            decoder_mesh_detail,
            decoder_mesh_detail_context,
            mesh_detail_coarse_depth,
            mesh_detail_fine_z,
            mesh_detail_local_depth,
            mesh_detail_fine_side,
            mesh_detail_fine_context,
            fine_context_depth,
            mesh_compact_features,
        )
        if args.native_grid
        else make_shape_codec(
            args.detail_grid,
            args.fine_encoder,
            args.super_grid,
            context_depth,
            args.fine_image_grid,
            compact_decoder_context,
            patch_field_side,
        )
    ).to(device)
    native_latent_side = codec.latent_side if args.native_grid else 8
    lattice_side = latent_grid_size(
        side, args.detail_grid, args.super_grid, args.native_grid, native_latent_side
    )
    codec_batch_size = args.batch_size if source is None and side >= 128 else 32
    loader = DataLoader(volumes["train"], batch_size=codec_batch_size, shuffle=True)
    if source is not None:
        source_side = source.get("grid_size", 20)
        adding_detail = args.detail_grid and not source.get("detail_grid", False)
        adding_super = args.super_grid and not source.get("super_grid", False)
        if args.super_grid_only and adding_detail:
            parser.error("--super-grid-only requires an existing detail grid")
        if (
            source_side * (2 if adding_detail else 1) * (2 if adding_super else 1)
            != side
        ):
            raise ValueError("the geometry grid must match the pretrained shape codec")
        expected = set()
        if args.fine_image_grid and not previous_fine_grid:
            expected.update(
                f"image_detail.{name}" for name in codec.image_detail.state_dict()
            )
        if context_depth and not previous_context_depth:
            expected.update(f"context.{name}" for name in codec.context.state_dict())
        if decoder_mesh_detail and not previous_mesh_detail:
            expected.update(
                f"mesh_detail.{name}" for name in codec.mesh_detail.state_dict()
            )
        if decoder_mesh_detail_context and not previous_mesh_detail_context:
            expected.update(
                f"mesh_detail_context.{name}"
                for name in codec.mesh_detail_context.state_dict()
            )
        if mesh_detail_coarse_depth and not previous_mesh_detail_coarse_depth:
            expected.update(
                f"mesh_detail_coarse.{name}"
                for name in codec.mesh_detail_coarse.state_dict()
            )
        if mesh_detail_fine_z and not previous_mesh_detail_fine_z:
            expected.update(
                f"mesh_detail_fine_z.{name}"
                for name in codec.mesh_detail_fine_z.state_dict()
            )
        if mesh_detail_local_depth and not previous_mesh_detail_local_depth:
            expected.update(
                f"mesh_detail_local.{name}"
                for name in codec.mesh_detail_local.state_dict()
            )
        if mesh_detail_fine_side and not previous_mesh_detail_fine_side:
            expected.update(
                f"mesh_detail_fine.{name}"
                for name in codec.mesh_detail_fine.state_dict()
            )
        if mesh_detail_fine_context and not previous_mesh_detail_fine_context:
            expected.update(
                f"mesh_detail_fine_context.{name}"
                for name in codec.mesh_detail_fine_context.state_dict()
            )
        if fine_context_depth and not previous_fine_context_depth:
            expected.update(
                f"mesh_detail_fine_context_blocks.{name}"
                for name in codec.mesh_detail_fine_context_blocks.state_dict()
            )
        if adding_detail:
            expected.update(f"detail.{name}" for name in codec.detail.state_dict())
        if args.fine_encoder and not source.get("fine_encoder", False):
            expected.update(
                f"fine_encoder.{name}" for name in codec.fine_encoder.state_dict()
            )
        if adding_super:
            for prefix in ("high_input", "high_detail"):
                expected.update(
                    f"{prefix}.{name}" for name in getattr(codec, prefix).state_dict()
                )
        if expected:
            result = codec.load_state_dict(source["codec"], strict=False)
            if result.unexpected_keys or set(result.missing_keys) != expected:
                raise ValueError("incompatible weights for detail-grid initialization")
        else:
            codec.load_state_dict(source["codec"])
    else:
        optimizer = torch.optim.AdamW(codec.parameters(), lr=0.002)
        for _ in range(args.codec_epochs):
            for (target,) in loader:
                target = target.to(device)
                loss = volume_loss(codec.decode(codec.encode(target)), target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    if args.codec_adaptation_epochs:
        adapt_fine_codec(
            codec,
            volumes["train"],
            device,
            args.batch_size,
            args.codec_adaptation_epochs,
        )
    codec.eval().requires_grad_(False)
    teacher_codec = (
        deepcopy(codec)
        if args.optimized_field_weight or args.optimized_mesh_weight
        else None
    )
    teacher_mesh_head = (
        deepcopy(mesh_head).eval().requires_grad_(False)
        if args.optimized_mesh_weight
        else None
    )
    retention_codec = (
        deepcopy(codec)
        if args.detail_retention_report and previous_mesh_detail
        else None
    )
    retention_mesh_head = (
        deepcopy(mesh_head).eval().requires_grad_(False)
        if args.retained_mesh_head_lr_ratio is not None
        or (
            args.detail_retention_report
            and reference_compact_mesh
            and thin_axis_bounds != reference_thin_axis_bounds
        )
        else None
    )
    if retention_mesh_head is not None:
        retention_mesh_head.thin_axis_bounds = reference_thin_axis_bounds
    codec_scores = assess(codec, None, volumes, device, side, args.batch_size)
    print(json.dumps({"codec": codec_scores}), flush=True)
    normalization = None
    if args.continue_images:
        normalization = source.get("normalization")
        if normalization is not None:
            normalization = tuple(t.to(device) for t in normalization)
        if args.fine_image_grid:
            normalization = extend_detail_normalization(normalization)
        if patch_field:
            normalization = extend_detail_normalization(
                normalization, patch_field_side**3
            )
    elif args.normalize_latent:
        with torch.no_grad():
            codes = torch.cat([codec.encode(target.to(device)) for (target,) in loader])
            normalization = (
                codes.mean(dim=(0, 2, 3, 4), keepdim=True),
                codes.std(dim=(0, 2, 3, 4), keepdim=True).clamp(min=0.1),
            )
    dataset_type = (
        IndexedTrainingDataset
        if (
            args.adaptive_prefix
            or args.uniform_probes
            or args.optimized_latent_targets
            or args.grid_boundary_targets
        )
        else TrainingDataset
    )
    training = dataset_type(
        args.dataset,
        "train",
        cfg,
        8,
        1024 if args.surface_weight or args.mesh_surface_weight else 1,
        ("image",),
        FIXED_TRAINING_VIEW_SEED,
        geometry_anchors=args.anchors,
        depth_targets=args.depth_targets,
        single_view_probability=None
        if args.view_count_cycle or args.paired_prefix
        else 0.5,
        view_count_cycle=(8,) if args.paired_prefix else args.view_count_cycle,
        surface_map_targets=surface_targets,
        surface_bracket_targets=args.surface_brackets,
        include_view_cameras=bool(
            args.visible_ray_weight
            or args.view_depth_weight
            or args.ray_fusion_weight
            or args.view_elevation_weight
            or args.photo_ray_boundary_weight
            or args.photo_ray_thickness_weight
            or args.surface_lift_camera_coordinates
            or args.patch_correspondence_weight
        ),
        balance_prefix_elevation=args.balance_prefix_elevation,
        spread_resampled_views=args.spread_resampled_views,
        cover_resampled_prefixes=args.cover_resampled_prefixes,
        cover_resampled_groups=args.cover_resampled_groups,
        **({"include_view_indices": True} if args.photo_ray_gap_targets else {}),
    )
    gap_targets = (
        PhotoRayGapTargets(
            args.photo_ray_gap_targets,
            args.dataset / "manifest.json",
            training.records,
            training.manifest["views"],
            visibility_path=args.photo_ray_gap_visibility,
        )
        if args.photo_ray_gap_targets
        else None
    )
    retention_margins = (
        retained_training_margins(
            args.detail_retention_report,
            args.from_codec,
            training,
            paired_probes=args.detail_retention_paired_probes,
        )
        if args.detail_retention_report
        else None
    )
    scheduled_replay = (
        load_training_replay(
            args.training_replay_schedule,
            args.dataset / "manifest.json",
            training.records,
            args.image_epochs,
        )
        if args.training_replay_schedule
        else None
    )
    fallback_models = {}
    for checkpoint, report in zip(
        args.detail_retention_fallback_checkpoint,
        args.detail_retention_fallback_report,
        strict=True,
    ):
        secondary = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        if not same_checkpoint_value(
            retention_conditioning(source), retention_conditioning(secondary)
        ):
            raise ValueError(
                "retention teachers must share image conditioning and mesh extraction"
            )
        secondary_margins = retained_training_margins(
            report,
            checkpoint,
            training,
            paired_probes=args.detail_retention_paired_probes,
        )
        fallback_assets = [
            index
            for index, (primary_margin, secondary_margin) in enumerate(
                zip(retention_margins, secondary_margins, strict=True)
            )
            if secondary_margin is not None and primary_margin is None
        ]
        if fallback_assets:
            fallback_codec = codec_from_checkpoint(secondary)
            fallback_codec.load_state_dict(secondary["codec"])
            fallback_codec.to(device).eval().requires_grad_(False)
            fallback_head = None
            if not same_checkpoint_value(
                source.get("mesh_head"), secondary.get("mesh_head")
            ):
                if not args.detail_retention_band or not args.surface_brackets:
                    parser.error(
                        "a different fallback mesh head needs surface brackets"
                    )
                fallback_head = (
                    mesh_head_from_checkpoint(
                        secondary, coarse_displacement=args.mesh_coarse_displacement
                    )
                    .to(device)
                    .eval()
                    .requires_grad_(False)
                )
            for index in fallback_assets:
                retention_margins[index] = secondary_margins[index]
                fallback_models[index] = (fallback_codec, fallback_head)
        del secondary
    retained_assets = None
    guard_prefixes = {}
    hard_single_guards = []
    if retention_margins is not None:
        retained_assets = [margin is not None for margin in retention_margins]
        if args.detail_retention_guard_margin is not None:
            for index, margins in enumerate(retention_margins):
                if (
                    margins is None
                    or min(margins)[0] >= args.detail_retention_guard_margin
                ):
                    continue
                guard_prefixes[index] = (
                    [
                        views
                        for margin, views in margins
                        if margin < args.detail_retention_guard_margin
                    ]
                    if args.detail_retention_all_guard_prefixes
                    else [min(margins)[1]]
                )
        hard_examples = [i for i, passed in enumerate(retained_assets) if not passed]
        if args.detail_retention_guard_hard_single:
            primary_view_margins = retained_training_margins(
                args.detail_retention_report,
                args.from_codec,
                training,
                paired_probes=args.detail_retention_paired_probes,
                keep_failed=True,
            )
            hard_single_guards = [
                index
                for index in hard_examples
                if primary_view_margins[index] is not None
                and primary_view_margins[index][0][0]
                < args.detail_retention_guard_margin
            ]
        print(
            json.dumps(
                {
                    "retained_assets": sum(retained_assets),
                    "targeted_assets": len(hard_examples),
                    "fallback_assets": len(fallback_models),
                    "hard_single_guards": hard_single_guards,
                    "retention_guard_prefixes": (
                        guard_prefixes
                        if args.detail_retention_all_guard_prefixes
                        else {
                            index: views[0] for index, views in guard_prefixes.items()
                        }
                    ),
                }
            ),
            flush=True,
        )
    probes = (
        UniformGeometryProbes(
            args.uniform_probes,
            args.dataset / "manifest.json",
            training.records,
            args.uniform_probe_count,
            device,
            local_occupancy=bool(args.local_occupied_weight),
            stratify=bool(args.stratified_positive_probes),
            interior_path=args.stratified_interior_probes,
        )
        if args.uniform_probes
        else None
    )
    boundary_targets = (
        GridBoundaryTargets(
            args.grid_boundary_targets,
            args.dataset / "manifest.json",
            [row["digest"] for row, _ in training.records],
            side,
            device,
        )
        if args.grid_boundary_targets
        else None
    )
    mesh_boundary_targets = (
        GridBoundaryTargets(
            args.mesh_grid_boundary_targets,
            args.dataset / "manifest.json",
            [row["digest"] for row, _ in training.records],
            mesh_target_resolution,
            device,
            samples=args.mesh_grid_boundary_samples,
            spatial_bins=args.mesh_grid_spatial_bins,
            hard_sites=args.mesh_grid_hard_sites,
            hard_by_view=args.mesh_grid_hard_by_view,
        )
        if args.mesh_grid_boundary_targets
        else None
    )
    mesh_replay_targets = (
        MeshErrorReplay(
            args.mesh_error_replay,
            args.dataset / "manifest.json",
            args.from_codec,
            training.records,
            device,
        )
        if args.mesh_error_replay
        else None
    )
    if (
        args.mesh_error_replay_margin_distance is not None
        or args.mesh_error_replay_exterior_priority is not None
    ) and mesh_replay_targets.distances is None:
        parser.error("distance-based replay needs true distances in the replay archive")
    mesh_orthographic_targets = (
        OrthographicTargets(
            args.mesh_orthographic_targets,
            args.dataset / "manifest.json",
            [row["digest"] for row, _ in training.records],
            device,
            include_interiors=bool(
                args.mesh_thin_interior_weight
                or (
                    args.mesh_interval_boundary_weight
                    and not args.mesh_full_ray_targets
                )
            ),
            bracket=args.mesh_thin_brackets,
        )
        if args.mesh_orthographic_targets
        else None
    )
    mesh_interval_targets = (
        FullRayBoundaryTargets(
            args.mesh_full_ray_targets,
            args.dataset / "manifest.json",
            [row["digest"] for row, _ in training.records],
            device,
            paired_profiles=args.mesh_paired_ray_profiles,
        )
        if args.mesh_full_ray_targets
        else mesh_orthographic_targets
    )
    refined_interval_loss = (
        partial(
            mesh_paired_ray_profile_loss,
            balance_sides=args.mesh_ray_profile_balance_sides,
        )
        if args.mesh_paired_ray_profiles
        else mesh_interval_boundary_loss
    )
    latent_source_digest = None
    if args.optimized_latent_source:
        target_source = torch.load(
            args.optimized_latent_source, map_location="cpu", weights_only=True
        )
        manifest_digest = file_digest(args.dataset / "manifest.json")
        if (
            target_source.get("fixed_training_examples") != manifest_digest
            or source.get("fixed_training_examples") != manifest_digest
            or not same_checkpoint_value(
                target_source.get("normalization"), source.get("normalization")
            )
        ):
            parser.error(
                "the continued and original latent checkpoints must share the training manifest and normalization"
            )
        latent_source_digest = file_digest(args.optimized_latent_source)
        del target_source
    optimized_targets = (
        load_optimized_latents(
            args.optimized_latent_targets,
            args.dataset / "manifest.json",
            args.optimized_latent_source or args.from_codec,
            training.records,
            lattice_side,
            device,
        )
        if args.optimized_latent_targets
        else None
    )
    encoder_source = source
    if args.bridge_from:
        encoder_source = torch.load(
            args.bridge_from, map_location="cpu", weights_only=True
        )
        if (
            encoder_source.get("latent_adapter", False)
            or encoder_source.get("image_architecture", "pooled") != "pooled"
        ):
            raise ValueError("bridge input must be an unadapted pooled image encoder")
    adapter = bool(
        args.bridge_from
        or (args.continue_images and source.get("latent_adapter", False))
    )
    image_lattice_side = lattice_side
    if adapter:
        encoder_lattice = latent_grid_size(
            encoder_source["grid_size"],
            encoder_source.get("detail_grid", False),
            encoder_source.get("super_grid", False),
            encoder_source.get("native_grid", False),
            encoder_source.get("native_latent_side", 8),
        )
        image_lattice_side = encoder_source.get("image_latent_side", encoder_lattice)
        if args.shape_basis_rank != encoder_source.get("shape_basis_rank", 0):
            parser.error("bridged encoders must retain the source shape basis rank")
    if args.patch_at_output and not (adapter and image_lattice_side < lattice_side):
        parser.error("--patch-at-output requires a bridge to a larger lattice")
    if args.continue_images and encoder_source.get("patch_refinement", False):
        if args.patch_photo_context != encoder_source.get("patch_photo_context", False):
            parser.error("continuing patch refinement requires the same photo context")
        if args.patch_at_output != encoder_source.get("patch_at_output", False):
            parser.error("retain the location of an existing patch refinement")
    previous_width = (
        encoder_source.get("image_projection_width", 256)
        if args.continue_images or args.bridge_from
        else 256
    )
    projection_width = args.image_projection_width or previous_width
    single_view_context = (encoder_source or {}).get("single_view_context", False)
    previous_basis_refinement = (
        encoder_source.get("basis_refinement_start")
        if args.continue_images or args.bridge_from
        else None
    )
    basis_refinement_start = (
        args.shape_basis_resume_retained
        if args.shape_basis_refinement
        else previous_basis_refinement
    )
    if previous_basis_refinement is not None and (
        basis_refinement_start != previous_basis_refinement
        or args.shape_basis_rank != encoder_source["shape_basis_rank"]
    ):
        parser.error("continuing a basis refinement requires the same shape directions")
    if (args.continue_images or args.bridge_from) and projection_width < previous_width:
        parser.error(
            "continuing the pooled projection requires retaining its previous width"
        )
    if (
        (args.continue_images or args.bridge_from)
        and encoder_source.get("photo_ray_context", False)
        and (
            not args.photo_ray_context
            or encoder_source.get("photo_ray_context_high_res", False)
            != args.photo_ray_context_high_res
        )
    ):
        parser.error("retain the photo ray context and its resolution when continuing")
    pretrained_rgb_config = None
    if args.continue_images or args.bridge_from:
        pretrained_rgb_config = encoder_source.get("pretrained_rgb_config")
    if args.pretrained_rgb_backbone is not None:
        if pretrained_rgb_config is not None:
            parser.error("the continued checkpoint already contains the RGB backbone")
        pretrained_rgb_config = json.loads(
            (args.pretrained_rgb_backbone / "config.json").read_text()
        )
    encoder = make_shape_encoder(
        image_lattice_side,
        args.image_architecture,
        args.view_fusion,
        args.patch_refinement,
        args.confidence_fusion,
        args.surface_map_targets is not None,
        args.patch_depth,
        adapter,
        args.detail_image_projection,
        bool(args.ray_fusion_weight),
        args.ray_patch_input,
        args.shape_basis_rank,
        lattice_side,
        args.patch_view_context,
        args.patch_at_output,
        bool(args.view_elevation_weight),
        projection_width,
        args.surface_lift_view_context,
        args.fine_image_grid,
        single_view_context,
        fine_image_token_side,
        args.frame_context,
        basis_refinement_start,
        args.surface_lift_evidence_factor,
        args.surface_lift_camera_coordinates,
        args.photo_ray_context,
        args.photo_ray_context_high_res,
        pretrained_rgb_config,
        args.patch_photo_context,
        patch_field_side,
        args.patch_field_fine_queries,
    ).to(device)
    if args.pretrained_rgb_backbone is not None:
        from transformers import Dinov2Model

        backbone = Dinov2Model.from_pretrained(
            args.pretrained_rgb_backbone, local_files_only=True
        )
        encoder.pretrained_rgb.backbone.load_state_dict(backbone.state_dict())
        del backbone
    shape_basis_stats = None
    coefficient_priority = None
    coefficient_retained = None
    if args.continue_images or args.bridge_from:
        expected = set()
        source = encoder_source
        if args.pretrained_rgb_backbone is not None:
            expected.update(
                f"pretrained_rgb.{key}" for key in encoder.pretrained_rgb.state_dict()
            )
        if args.photo_ray_context and not source.get("photo_ray_context", False):
            expected.update(
                f"photo_ray_context.{key}"
                for key in encoder.photo_ray_context.state_dict()
            )
        if basis_refinement_start is not None and previous_basis_refinement is None:
            expected.update(
                f"shape_basis.coefficient_refinement.{key}"
                for key in encoder.shape_basis.coefficient_refinement.state_dict()
            )
        if args.frame_context and not source.get("frame_context", False):
            if not source.get("object_frame", False):
                parser.error(
                    "initializing frame context requires an externally framed source"
                )
            expected.add("frame_context.weight")
        if args.fine_image_grid and not source.get("fine_image_grid", False):
            expected.update(
                f"fine_image.{name}" for name in encoder.fine_image.state_dict()
            )
        if args.bridge_from:
            expected.update(
                f"latent_adapter.{name}" for name in encoder.latent_adapter.state_dict()
            )
        if args.view_fusion and not source.get("view_fusion", False):
            expected.update(f"fusion.{name}" for name in encoder.fusion.state_dict())
        if args.ray_fusion_weight and not source.get("ray_fusion", False):
            expected.update(
                f"ray_fusion.{name}" for name in encoder.ray_fusion.state_dict()
            )
        elif args.ray_patch_input and not source.get("ray_patch_input", False):
            expected.update(
                f"ray_fusion.patch_projection.{name}"
                for name in encoder.ray_fusion.patch_projection.state_dict()
            )
        if args.detail_image_projection and not source.get(
            "detail_image_projection", False
        ):
            expected.update(
                f"detail_image.{name}" for name in encoder.detail_image.state_dict()
            )
        if args.view_elevation_weight and not source.get("view_elevation", False):
            for module_name in ("elevation_head", "elevation_context"):
                module = getattr(encoder, module_name)
                expected.update(f"{module_name}.{name}" for name in module.state_dict())
        previous_basis_rank = source.get("shape_basis_rank", 0)
        adding_basis = args.shape_basis_rank and not previous_basis_rank
        expanding_basis = 0 < previous_basis_rank < args.shape_basis_rank
        encoder_weights = source["encoder"]
        if (
            args.fine_image_grid
            and previous_fine_grid
            and fine_image_token_side != previous_token_side
        ):
            encoder_weights = dict(encoder_weights)
            key = "fine_image.positions"
            positions = encoder_weights[key].T.reshape(
                1, -1, previous_token_side, previous_token_side
            )
            encoder_weights[key] = (
                F.interpolate(
                    positions,
                    size=(fine_image_token_side, fine_image_token_side),
                    mode="bilinear",
                    align_corners=False,
                )[0]
                .flatten(1)
                .T.contiguous()
            )
        if projection_width > previous_width:
            encoder_weights = widen_projection_weights(encoder, encoder_weights)
        if adding_basis or expanding_basis:
            if args.patch_only:
                parser.error("--patch-only can reuse an existing shape basis")
            if optimized_targets is None:
                parser.error(
                    "a new or expanded shape basis requires --optimized-latent-targets"
                )
            if expanding_basis:
                encoder_weights = dict(encoder_weights)
                basis_state = encoder.shape_basis.state_dict()
                for name in ("basis", "coefficients.weight", "coefficients.bias"):
                    key = f"shape_basis.{name}"
                    widened = basis_state[name].clone()
                    widened[:previous_basis_rank].copy_(encoder_weights[key])
                    encoder_weights[key] = widened
            else:
                expected.update(
                    f"shape_basis.{name}" for name in encoder.shape_basis.state_dict()
                )
        if args.patch_refinement and not source.get("patch_refinement", False):
            expected.update(
                f"patch_refinement.{name}"
                for name in encoder.patch_refinement.state_dict()
            )
            if args.patch_photo_context:
                expected.add("patch_photo_context.weight")
        elif args.patch_refinement:
            for index in range(source.get("patch_depth", 1) - 1, args.patch_depth - 1):
                for name in ("repeated_reads", "spatial_refine"):
                    module = getattr(encoder.patch_refinement, name)[index]
                    expected.update(
                        f"patch_refinement.{name}.{index}.{key}"
                        for key in module.state_dict()
                    )
            if args.patch_view_context and not source.get("patch_view_context", False):
                expected.update(
                    f"patch_refinement.view_context.{name}"
                    for name in encoder.patch_refinement.view_context.state_dict()
                )
        if (
            patch_field
            and not source.get("patch_field_residual", False)
            and source.get("patch_refinement", False)
        ):
            expected.update(
                f"patch_refinement.field_residual.{name}"
                for name in encoder.patch_refinement.field_residual.state_dict()
            )
            if args.patch_field_fine_queries:
                expected.update(
                    f"patch_refinement.{name}"
                    for name in encoder.patch_refinement.state_dict()
                    if name.startswith("fine_")
                )
        if args.confidence_fusion and not source.get("confidence_fusion", False):
            expected.update(
                f"confidence.{name}" for name in encoder.confidence.state_dict()
            )
        if args.surface_map_targets and not source.get("surface_lift", False):
            expected.update(
                f"surface_lift.{name}" for name in encoder.surface_lift.state_dict()
            )
        elif args.surface_lift_view_context and not source.get(
            "surface_lift_view_context", False
        ):
            expected.update(
                f"surface_lift.view_context.{name}"
                for name in encoder.surface_lift.view_context.state_dict()
            )
        if args.super_grid_only and expected:
            parser.error("--super-grid-only requires an unchanged image encoder")
        if expected:
            result = encoder.load_state_dict(encoder_weights, strict=False)
            if result.unexpected_keys or set(result.missing_keys) != expected:
                raise ValueError(
                    "incompatible encoder weights for residual initialization"
                )
        else:
            encoder.load_state_dict(encoder_weights)
        if args.shape_basis_resume_retained is not None:
            if (
                adding_basis
                or args.shape_basis_expand_resumed != expanding_basis
                or args.shape_basis_resume_retained >= previous_basis_rank
                or (
                    not expanding_basis and previous_basis_rank != args.shape_basis_rank
                )
            ):
                parser.error(
                    "continued coefficient supervision must preserve the source directions"
                )
            coefficient_retained = args.shape_basis_resume_retained
            previous_basis = source.get("shape_basis_supervision")
            additions_digest = file_digest(args.shape_basis_additions)
            if previous_basis and (
                previous_basis["retained"] != coefficient_retained
                or previous_basis["additions_sha256"] != additions_digest
            ):
                parser.error(
                    "resumed basis weights require the original direction split and training cohort"
                )
            if (
                previous_basis
                and previous_basis["latent_source_sha256"] != latent_source_digest
            ):
                if latent_source_digest != file_digest(args.from_codec):
                    parser.error(
                        "refreshed latent targets must come from the checkpoint being resumed"
                    )
                print(
                    json.dumps({"shape_basis_targets_refreshed": str(args.from_codec)}),
                    flush=True,
                )
            weights, priority = shape_basis_cohort_weights(
                args.shape_basis_additions, training.records
            )
            coefficient_priority = priority.to(device)
            if expanding_basis:
                shape_codes = optimized_targets
                if normalization is not None:
                    center, scale = normalization
                    shape_codes = (shape_codes - center) / scale
                shape_basis_stats = encoder.shape_basis.initialize(
                    encoder.project[-1],
                    shape_codes,
                    previous_basis_rank,
                    shape_weights=weights,
                )
                print(json.dumps({"shape_basis": shape_basis_stats}), flush=True)
            if args.shape_basis_training_gain != 1:
                resume_shape_basis_gain(
                    encoder.shape_basis,
                    coefficient_retained,
                    args.shape_basis_training_gain,
                )
            print(
                json.dumps(
                    {
                        "shape_basis_resume": {
                            "rank": args.shape_basis_rank,
                            "retained": coefficient_retained,
                            "priority_assets": int(priority.sum()),
                            "training_gain": args.shape_basis_training_gain,
                        }
                    }
                ),
                flush=True,
            )
        elif args.shape_basis_additions and not (adding_basis or expanding_basis):
            parser.error(
                "--shape-basis-additions requires new basis directions or a continued supervised basis"
            )
        if (
            adding_basis or expanding_basis
        ) and args.shape_basis_resume_retained is None:
            shape_codes = optimized_targets
            if normalization is not None:
                center, scale = normalization
                shape_codes = (shape_codes - center) / scale
            weights = None
            if args.shape_basis_additions:
                weights, priority = shape_basis_cohort_weights(
                    args.shape_basis_additions, training.records
                )
            shape_basis_stats = encoder.shape_basis.initialize(
                encoder.project[-1],
                shape_codes,
                previous_basis_rank,
                shape_weights=weights,
            )
            if weights is not None:
                shape_basis_stats["priority_assets"] = int(priority.sum())
                shape_basis_stats["priority_asset_weight"] = float(weights[priority][0])
                shape_basis_stats["additions_sha256"] = file_digest(
                    args.shape_basis_additions
                )
                if args.shape_basis_coefficient_weight:
                    coefficient_priority = priority.to(device)
                    coefficient_retained = previous_basis_rank
                if args.shape_basis_training_gain != 1:
                    encoder.shape_basis.new_direction_gain = (
                        previous_basis_rank,
                        args.shape_basis_training_gain,
                    )
                    shape_basis_stats["training_gain"] = args.shape_basis_training_gain
            print(json.dumps({"shape_basis": shape_basis_stats}), flush=True)
        del encoder_weights
    previous_match_head = (
        source.get("photo_match_head")
        if args.continue_images and args.photo_match_targets
        else None
    )
    previous_location_head = (
        source.get("photo_location_head")
        if args.continue_images and args.photo_location_weight
        else None
    )
    previous_view_depth_head = (
        source.get("photo_depth_head")
        if args.continue_images and args.view_depth_weight
        else None
    )
    short_view_teacher = (
        ShortViewGeometryTeacher(
            source,
            torch.load(args.short_view_teacher, map_location="cpu", weights_only=True),
            device,
            args.object_frame,
        )
        if args.short_view_teacher
        else None
    )
    del source
    del encoder_source
    bridge_error = (
        initialize_latent_adapter(
            encoder, codec, training, normalization, args.object_frame, side, device
        )
        if args.bridge_from
        else None
    )
    if bridge_error is not None:
        print(json.dumps({"geometry_weighted_bridge_mse": bridge_error}), flush=True)
    retention_encoder = (
        deepcopy(encoder).eval().requires_grad_(False)
        if args.retained_image_projection_lr_ratio is not None
        or args.retained_image_detail_lr_ratio is not None
        or args.retained_image_features_lr_ratio is not None
        else None
    )
    depth_head = None
    if freeze_base:
        encoder.requires_grad_(False)
    if args.super_grid_only:
        encoder.eval()
    if args.patch_only or args.shape_basis_only:
        branch = (
            encoder.shape_basis if args.shape_basis_only else encoder.patch_refinement
        )
        branch.requires_grad_(True)
    if args.learn_shape_basis:
        encoder.shape_basis.basis = nn.Parameter(encoder.shape_basis.basis)
    geometry_parameter_count = sum(
        parameter.numel()
        for module in (encoder, codec, mesh_head)
        if module is not None
        for parameter in module.parameters()
    )
    if (
        args.geometry_parameter_limit is not None
        and geometry_parameter_count >= args.geometry_parameter_limit
    ):
        parser.error(
            f"geometry has {geometry_parameter_count:,} parameters and must stay below "
            f"{args.geometry_parameter_limit:,}"
        )
    print(json.dumps({"geometry_parameters": geometry_parameter_count}), flush=True)
    parameters = [
        parameter for parameter in encoder.parameters() if parameter.requires_grad
    ]
    match_head = None
    location_head = None
    view_depth_head = None
    auxiliary_ray_head = None
    if args.photo_ray_interval_weight and not args.photo_ray_context:
        auxiliary_ray_head = photo_ray_interval_head().to(device)
        parameters.extend(auxiliary_ray_head.parameters())
    if args.photo_match_targets:
        match_head = nn.Conv2d(96, 32, 1).to(device)
        if previous_match_head is not None:
            match_head.load_state_dict(previous_match_head)
        parameters.extend(match_head.parameters())
    if args.photo_location_weight:
        with torch.random.fork_rng(devices=[]):
            location_head = surface_coordinate_head().to(device)
        if previous_location_head is not None:
            location_head.load_state_dict(previous_location_head)
        parameters.extend(location_head.parameters())
    if args.view_depth_weight:
        with torch.random.fork_rng(devices=[]):
            view_depth_head = nn.Sequential(
                nn.Conv2d(96, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, 2, 1)
            ).to(device)
        if previous_view_depth_head is not None:
            view_depth_head.load_state_dict(previous_view_depth_head)
        parameters.extend(view_depth_head.parameters())
    if args.depth_targets:
        depth_head = nn.Sequential(
            nn.Conv2d(96, 48, 3, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(48, 32, 4, 2, 1),
            nn.GELU(),
            nn.ConvTranspose2d(32, 2, 4, 2, 1),
        ).to(device)
        parameters.extend(depth_head.parameters())
    mesh_detail_blocks = ()
    if decoder_mesh_detail:
        mesh_detail_blocks = tuple(
            block
            for block in (
                codec.mesh_detail,
                codec.mesh_detail_context,
                codec.mesh_detail_coarse,
                codec.mesh_detail_fine_z,
                codec.mesh_detail_local,
                codec.mesh_detail_fine,
                codec.mesh_detail_fine_context,
                codec.mesh_detail_fine_context_blocks,
            )
            if block is not None
        )
    groups = [{"params": parameters}] if parameters else []
    if args.tune_decoder:
        codec.decoder.requires_grad_(True)
        groups.append(
            {
                "params": codec.decoder.parameters(),
                "lr": args.image_lr * args.decoder_lr_ratio,
            }
        )
        if context_depth:
            codec.context.requires_grad_(True)
            groups.append({"params": codec.context.parameters()})
        for block in mesh_detail_blocks:
            groups.append({"params": block.requires_grad_(True).parameters()})
        if args.fine_image_grid:
            codec.image_detail.requires_grad_(True)
            groups.append({"params": codec.image_detail.parameters()})
    if args.detail_grid and not freeze_base:
        codec.detail.requires_grad_(True)
        groups.append({"params": codec.detail.parameters()})
    if args.super_grid and (not freeze_base or args.super_grid_only):
        codec.high_detail.requires_grad_(True)
        groups.append({"params": codec.high_detail.parameters()})
    if mesh_head is not None:
        groups.append({"params": mesh_head.parameters()})
    if args.decoder_mesh_detail_only or args.tune_retained_decoder:
        for group in groups:
            for parameter in group["params"]:
                parameter.requires_grad_(False)
        encoder.eval()
        groups = [
            {"params": block.requires_grad_(True).parameters()}
            for block in mesh_detail_blocks
        ]
        if args.tune_retained_decoder:
            shared = [codec.decoder]
            if context_depth:
                shared.append(codec.context)
            groups.extend(
                {
                    "params": block.requires_grad_(True).parameters(),
                    "lr": args.image_lr * args.decoder_lr_ratio,
                }
                for block in shared
            )
        if args.retained_mesh_head_lr_ratio is not None:
            groups.append(
                {
                    "params": mesh_head.requires_grad_(True).parameters(),
                    "lr": args.image_lr * args.retained_mesh_head_lr_ratio,
                }
            )
        if args.retained_image_projection_lr_ratio is not None:
            groups.append(
                {
                    "params": encoder.project[-1].requires_grad_(True).parameters(),
                    "lr": args.image_lr * args.retained_image_projection_lr_ratio,
                }
            )
        if args.retained_image_detail_lr_ratio is not None:
            groups.append(
                {
                    "params": encoder.detail_image.requires_grad_(True).parameters(),
                    "lr": args.image_lr * args.retained_image_detail_lr_ratio,
                }
            )
        if args.retained_image_features_lr_ratio is not None:
            # Train the last two convolution/normalization stages before pooling.
            feature_layers = encoder.encoder[-8:-2]
            groups.append(
                {
                    "params": feature_layers.requires_grad_(True).parameters(),
                    "lr": args.image_lr * args.retained_image_features_lr_ratio,
                }
            )
    if args.train_mesh_metric_offset_only:
        encoder.eval().requires_grad_(False)
        codec.eval().requires_grad_(False)
        mesh_head.eval().requires_grad_(False)
        for parameter in parameters:
            parameter.requires_grad_(False)
        correction = mesh_head.metric_offset.train().requires_grad_(True)
        groups = [{"params": correction.parameters()}]
    if args.train_compact_correction_only:
        encoder.eval().requires_grad_(False)
        codec.eval().requires_grad_(False)
        mesh_head.eval().requires_grad_(False)
        correction = mesh_head.compact_correction.train().requires_grad_(True)
        groups = [{"params": correction.parameters()}]
    optimizer = torch.optim.AdamW(groups, lr=args.image_lr)
    curriculum = (
        PrefixCurriculum(
            len(training),
            device,
            args.short_prefix_share,
            args.adaptive_prefix_temperature,
            args.short_prefix_counts,
        )
        if args.adaptive_prefix
        else None
    )
    interval_generator = (
        torch.Generator(device=device).manual_seed(55109)
        if args.photo_ray_boundary_weight
        else None
    )
    thickness_generator = (
        torch.Generator(device=device).manual_seed(55113)
        if args.photo_ray_thickness_weight
        else None
    )
    patch_generator = (
        torch.Generator(device=device).manual_seed(55117)
        if args.patch_correspondence_weight
        else None
    )
    fine_patch_generator = (
        torch.Generator(device=device).manual_seed(55121)
        if args.patch_field_fine_correspondence_weight
        else None
    )
    ray_generator = (
        torch.Generator(device=device).manual_seed(31933)
        if args.visible_ray_weight or args.ray_fusion_weight
        else None
    )
    teacher_generator = (
        torch.Generator(device=device).manual_seed(757411)
        if args.surface_lift_teacher_share
        else None
    )
    short_view_options = {}
    supervise_full_surface = args.surface_lift_view_context and args.paired_prefix
    full_view_options = {"return_surface": True} if supervise_full_surface else {}
    if args.surface_map_targets and not supervise_full_surface:
        short_view_options["return_surface"] = True
    elif depth_head is not None:
        short_view_options["return_features"] = True
    share_paired_views = args.paired_prefix and isinstance(encoder, ImageShapeEncoder)
    if args.mix_training_views:
        examples = MixedTrainingViews(
            training,
            resample_supervision=args.resample_fixed_supervision,
            rerender_path=args.fixed_appearance_cache,
            base_color_path=args.base_color_view_cache,
            use_recolored_views=args.recolored_shape_views,
            supervise_recolored_views=bool(args.recolor_repair_weight),
        )
    elif args.fixed_training_examples:
        examples = fixed_training_dataset(
            training, resample_supervision=args.resample_fixed_supervision
        )
    else:
        examples = training

    def save_image_checkpoint(path):
        save_checkpoint(
            path,
            {
                "encoder": image_encoder_state_dict(encoder),
                "codec": codec.state_dict(),
                "mesh_head": mesh_head.state_dict() if mesh_head is not None else None,
                "mesh_training_resolution": mesh_resolution,
                "mesh_coarse_displacement": args.mesh_coarse_displacement,
                "mesh_surface_normal_offset": mesh_head.surface_normal_offset
                if mesh_head is not None
                else 0.0,
                "mesh_surface_offset_groups": mesh_head.surface_offset_groups
                if mesh_head is not None
                else (),
                "mesh_world_logit_z_extent": mesh_head.world_logit_z_extent
                if mesh_head is not None
                else 1.0,
                "mesh_world_logit_surface_band": mesh_head.world_logit_surface_band
                if mesh_head is not None
                else None,
                "mesh_compact_bounds": compact_mesh,
                "mesh_thin_axis_bounds": thin_axis_bounds,
                "grid_size": side,
                "detail_grid": args.detail_grid,
                "fine_encoder": args.fine_encoder,
                "super_grid": args.super_grid,
                "native_grid": args.native_grid,
                "native_latent_side": native_latent_side,
                "decoder_context_depth": context_depth,
                "decoder_mesh_detail": decoder_mesh_detail,
                "decoder_mesh_detail_context": decoder_mesh_detail_context,
                "decoder_mesh_detail_coarse_depth": mesh_detail_coarse_depth,
                "decoder_mesh_detail_fine_z": mesh_detail_fine_z,
                "decoder_mesh_detail_local_depth": mesh_detail_local_depth,
                "decoder_mesh_detail_fine_side": mesh_detail_fine_side,
                "decoder_mesh_detail_fine_context": mesh_detail_fine_context,
                "decoder_mesh_detail_fine_context_depth": fine_context_depth,
                "decoder_mesh_compact_features": mesh_compact_features,
                "compact_decoder_context": compact_decoder_context,
                "fine_image_grid": args.fine_image_grid,
                "fine_image_token_side": fine_image_token_side,
                "frame_context": args.frame_context,
                "image_latent_side": image_lattice_side,
                "image_architecture": args.image_architecture,
                "image_projection_width": projection_width,
                "photo_ray_context": args.photo_ray_context,
                "photo_ray_context_high_res": args.photo_ray_context_high_res,
                "pretrained_rgb_config": pretrained_rgb_config,
                "single_view_context": single_view_context,
                "geometry_parameters": geometry_parameter_count,
                "object_frame": args.object_frame,
                "view_fusion": args.view_fusion,
                "ray_fusion": bool(args.ray_fusion_weight),
                "ray_patch_input": args.ray_patch_input,
                "shape_basis_rank": args.shape_basis_rank,
                "basis_refinement_start": basis_refinement_start,
                "shape_basis_supervision": (
                    {
                        "retained": coefficient_retained,
                        "additions_sha256": file_digest(args.shape_basis_additions),
                        "latent_source_sha256": latent_source_digest
                        or file_digest(args.from_codec),
                    }
                    if coefficient_priority is not None
                    else None
                ),
                "patch_refinement": args.patch_refinement,
                "patch_depth": args.patch_depth,
                "patch_photo_context": args.patch_photo_context,
                "patch_field_residual": patch_field,
                "patch_field_phase_side": patch_field_side,
                "patch_field_fine_queries": args.patch_field_fine_queries,
                "patch_view_context": args.patch_view_context,
                "patch_at_output": args.patch_at_output,
                "view_elevation": bool(args.view_elevation_weight),
                "fixed_training_examples": file_digest(args.dataset / "manifest.json")
                if args.fixed_training_examples
                else None,
                "resample_fixed_supervision": args.resample_fixed_supervision,
                "mixed_training_views": args.mix_training_views,
                "detail_image_projection": args.detail_image_projection,
                "latent_adapter": adapter,
                "confidence_fusion": args.confidence_fusion,
                "surface_lift": args.surface_map_targets is not None,
                "surface_lift_view_context": args.surface_lift_view_context,
                "surface_lift_supervise_all_views": supervise_full_surface,
                "surface_lift_evidence_factor": args.surface_lift_evidence_factor,
                "surface_lift_teacher_share": args.surface_lift_teacher_share,
                "surface_lift_camera_coordinates": args.surface_lift_camera_coordinates,
                "normalization": normalization,
                "photo_match_head": match_head.state_dict()
                if match_head is not None
                else None,
                "photo_location_head": location_head.state_dict()
                if location_head is not None
                else None,
                "photo_depth_head": view_depth_head.state_dict()
                if view_depth_head is not None
                else None,
            },
        )

    for epoch in range(args.image_epochs):
        teacher_share = args.surface_lift_teacher_share * max(
            0, 1 - epoch / max(args.image_epochs / 2, 1)
        )
        if args.mix_training_views:
            training.epoch = args.mixed_view_epoch_offset + epoch + 1
        elif args.resample_fixed_supervision:
            examples.epoch = epoch
        else:
            training.epoch = 0 if args.fixed_training_examples else epoch
        replay = (
            hard_examples * 2
            if retained_assets is not None
            else (
                curriculum.replay_indices(args.hard_asset_replay)
                if args.hard_asset_replay
                else []
            )
        )
        if scheduled_replay is not None:
            replay = scheduled_replay[epoch]
        exact_guard_views = {}
        if args.interleave_training_replay:
            loader = DataLoader(
                examples,
                batch_sampler=interleaved_training_batches(
                    len(examples), replay, args.batch_size, epoch
                ),
                num_workers=6,
            )
        elif replay or guard_prefixes or hard_single_guards:
            regular = BatchSampler(RandomSampler(examples), args.batch_size, False)
            extra = BatchSampler(SubsetRandomSampler(replay), args.batch_size, False)
            # Targeted retention guards run after the ordinary and replay batches.
            visits = [(index, 1) for index in hard_single_guards]
            guard = []
            if args.detail_retention_all_guard_prefixes:
                visits.extend(
                    (index, views)
                    for index, prefixes in guard_prefixes.items()
                    for views in prefixes
                )
            else:
                regular = list(regular)
                extra = list(extra)
                guard.extend(
                    BatchSampler(
                        SubsetRandomSampler(list(guard_prefixes) * 2),
                        args.batch_size,
                        False,
                    )
                )
            first_guard = len(regular) + len(extra)
            if visits:
                for position in torch.randperm(len(visits)).tolist():
                    index, views = visits[position]
                    exact_guard_views[first_guard + len(guard)] = views
                    guard.append([index])
            loader = DataLoader(
                examples, batch_sampler=[*regular, *extra, *guard], num_workers=6
            )
        else:
            loader = DataLoader(
                examples, batch_size=args.batch_size, shuffle=True, num_workers=6
            )
        costs = []
        retention_costs = []
        depth_costs, mask_costs, surface_costs = [], [], []
        position_costs, visibility_costs = [], []
        surface_pose_costs = []
        teacher_counts = []
        bracket_costs = []
        refined_bracket_costs = []
        grid_boundary_costs = []
        mesh_grid_boundary_costs = []
        mesh_replay_costs = []
        mesh_lovasz_costs = []
        normal_costs = []
        mesh_normal_costs = []
        paired_costs = []
        coefficient_costs = []
        correspondence_costs = []
        local_volume_costs = []
        excess_occupancy_costs = []
        missing_occupancy_costs = []
        coarse_mass_costs = []
        orthographic_costs = []
        distribution_costs = []
        mesh_orthographic_costs = []
        mesh_interval_boundary_costs = []
        mesh_thin_interior_costs = []
        transfer_costs = []
        probe_costs = []
        optimized_field_costs = []
        optimized_mesh_costs = []
        recolor_repair_costs = []
        local_occupied_costs = []
        hard_empty_costs = []
        view_evidence_costs = []
        short_view_teacher_costs = []
        ray_surface_costs, ray_space_costs, background_ray_costs = [], [], []
        ray_fusion_costs = []
        location_costs, location_visibility_costs = [], []
        view_depth_costs, relative_depth_costs = [], []
        photo_ray_interval_costs = []
        patch_correspondence_costs = []
        fine_correspondence_costs = []
        patch_field_costs = []
        photo_ray_boundary_costs = []
        photo_ray_thickness_costs = []
        photo_ray_gap_costs = []
        photo_ray_gap_support = (
            torch.zeros(2, dtype=torch.long, device=device)
            if args.photo_ray_gap_visibility
            else None
        )
        elevation_errors = []
        mesh_costs = []
        for batch_index, batch in enumerate(loader):
            target = (
                batch["anchor_occupied"].to(device).reshape(-1, 1, *(side,) * 3).float()
            )
            images, present = (
                batch["images"].to(device),
                batch["image_present"].to(device),
            )
            full_present = present
            if (
                curriculum is not None
                or probes is not None
                or optimized_targets is not None
                or boundary_targets is not None
            ):
                indices = batch["training_index"].to(device)
            if curriculum is not None:
                counts = curriculum.choose(indices, epoch)
                present = present & (
                    torch.arange(present.shape[1], device=device)[None]
                    < counts[:, None]
                )
            elif args.paired_prefix:
                present = paired_prefix_mask(present)
            guarded_views = exact_guard_views.get(batch_index)
            if (
                not args.detail_retention_all_guard_prefixes
                and guard_prefixes
                and epoch % 2 == 0
            ):
                prefixes = guard_prefixes.get(batch["training_index"].item())
                if prefixes and prefixes[0] < 8:
                    guarded_views = prefixes[0]
            if guarded_views is not None:
                present = full_present & (
                    torch.arange(present.shape[1], device=device)[None] < guarded_views
                )
            surface_maps = None
            if surface_targets is not None:
                surface_maps = batch["view_surface_maps"].to(device)
            if args.photo_ray_boundary_weight:
                ray_views = (0, images.shape[1] - 1)
                interval_points, interval_valid = sample_photo_interval_brackets(
                    surface_maps[:, ray_views],
                    batch["view_cameras"].to(device)[:, ray_views],
                    batch["view_dimensions"].to(device)[:, ray_views],
                    images.shape[-1],
                    generator=interval_generator,
                )
            if thickness_generator is not None:
                ray_views = (0, images.shape[1] - 1)
                thickness_points, thickness_target, thickness_valid = (
                    sample_photo_ray_thickness(
                        surface_maps[:, ray_views],
                        batch["view_cameras"].to(device)[:, ray_views],
                        batch["view_dimensions"].to(device)[:, ray_views],
                        images.shape[-1],
                        generator=thickness_generator,
                    )
                )
            if ray_generator is not None:
                cameras = batch["view_cameras"].to(device)
                ray_options = (
                    {"near_steps": (0.0, 0.0025, 0.006, 0.012, 0.018, 0.04, 0.09, 0.18)}
                    if args.mesh_visible_rays
                    else {}
                )
                ray_points, ray_valid = sample_visible_rays(
                    surface_maps,
                    cameras,
                    generator=ray_generator,
                    **ray_options,
                )
                background_points, background_valid = sample_background_rays(
                    surface_maps,
                    cameras,
                    batch["view_dimensions"].to(device),
                    images.shape[-1],
                    generator=ray_generator,
                )
                geometry_observations = (
                    ray_points,
                    ray_valid,
                    background_points,
                    background_valid,
                )
            frame_for_training = args.object_frame and (
                args.fixed_training_examples or torch.rand(()).item() >= 0.2
            )
            short_patch = full_patch = None
            fine_short_patch = fine_full_patch = None
            if patch_generator is not None or args.photo_background_negative_share:
                raw_intervals = surface_maps
            if patch_generator is not None:
                crop = images.new_zeros((*full_present.shape, 6))
            if frame_for_training:
                if patch_generator is not None:
                    images, surface_maps, valid_crop = frame_objects(
                        images, full_present, surface_maps, return_context=True
                    )
                    crop[full_present] = valid_crop
                elif surface_maps is None:
                    images = frame_objects(images, full_present)
                else:
                    images, surface_maps = frame_objects(
                        images, full_present, surface_maps
                    )
            if patch_generator is not None:
                patch = encoder.patch_refinement
                hits = patch_ray_hits(
                    raw_intervals,
                    batch["view_cameras"].to(device),
                    batch["view_dimensions"].to(device),
                    images.shape[-1],
                    full_present,
                    crop,
                    patch.patch_side,
                )
                short_patch = PatchCorrespondence(
                    hits,
                    present,
                    patch.latent_size,
                    patch.patch_side,
                    patch_generator,
                    args.patch_correspondence_full_image_share,
                )
                full_patch = PatchCorrespondence(
                    hits,
                    full_present,
                    patch.latent_size,
                    patch.patch_side,
                    patch_generator,
                    args.patch_correspondence_full_image_share,
                )
                if fine_patch_generator is not None:
                    fine_short_patch, fine_full_patch = (
                        PatchCorrespondence(
                            hits,
                            prefix,
                            2 * patch.latent_size,
                            patch.patch_side,
                            fine_patch_generator,
                            args.patch_correspondence_full_image_share,
                            sparse=True,
                        )
                        for prefix in (present, full_present)
                    )
            short_teacher = full_teacher = None
            if teacher_share:
                selected_teacher = (
                    torch.rand(
                        full_present.shape, device=device, generator=teacher_generator
                    )
                    < teacher_share
                )
                short_teacher = surface_maps[present], selected_teacher[present]
                full_teacher = (
                    surface_maps[full_present],
                    selected_teacher[full_present],
                )
                teacher_counts.append(selected_teacher[full_present].sum())
            encoded_views = None
            ray_intervals = None
            if share_paired_views:
                match_features, all_codes, ray_intervals = encoder.encode_views(
                    images, full_present, return_ray_intervals=True
                )
                encoded_views = (match_features, all_codes)
                selected = present[full_present]
                ray_evidence = (
                    encoder.ray_fusion.predict(all_codes, match_features)
                    if encoder.ray_fusion is not None
                    else None
                )
                code = encoder.fuse_views(
                    match_features[selected],
                    all_codes[selected],
                    present,
                    ray_evidence=None
                    if ray_evidence is None
                    else ray_evidence[selected],
                    surface_teacher=short_teacher,
                    patch_correspondence=short_patch,
                    fine_patch_correspondence=fine_short_patch,
                    **short_view_options,
                )
                full_code = encoder.fuse_views(
                    match_features,
                    all_codes,
                    full_present,
                    ray_evidence=ray_evidence,
                    surface_teacher=full_teacher,
                    patch_correspondence=full_patch,
                    fine_patch_correspondence=fine_full_patch,
                    **full_view_options,
                )
            else:
                code = encoder(images, present, **short_view_options)
                if args.paired_prefix:
                    full_code = encoder(images, full_present, **full_view_options)
            if args.surface_map_targets:
                if supervise_full_surface:
                    full_code, observed_maps = full_code
                    supervised_views = full_present
                else:
                    code, observed_maps = code
                    supervised_views = present
                targets = surface_maps[supervised_views]
                if args.surface_lift_camera_coordinates:
                    cameras = batch["view_cameras"].to(device)[supervised_views]
                    camera_position_cost, pose_cost = camera_surface_loss(
                        observed_maps, targets, cameras
                    )
                    pos, visibility_cost = surface_map_loss(
                        observed_maps.world, targets
                    )
                    position_cost = 0.5 * (pos + camera_position_cost)
                    surface_pose_costs.append(pose_cost.detach())
                else:
                    position_cost, visibility_cost = surface_map_loss(
                        observed_maps, targets
                    )
            elif depth_head is not None:
                code, features = code
                depth = batch["view_depths"].to(device)[present]
                mask_cost, depth_cost = image_geometry_loss(depth_head(features), depth)
            target_code = (
                codec.encode(target)
                if optimized_targets is None
                else optimized_targets[indices]
            )
            reference_code = target_code
            prefix_latent = code
            if normalization is not None:
                center, scale = normalization
                prefix_latent = code * scale + center
                if (args.fine_image_grid or patch_field) and center.ndim > 1:
                    target_code = (target_code - center[:, :32]) / scale[:, :32]
                else:
                    target_code = (target_code - center) / scale
            if patch_field:
                reconstructed, prefix_detail, prefix_patch_field = (
                    codec.decode_with_patch_field(prefix_latent)
                )
            else:
                reconstructed, prefix_detail = decode_geometry(codec, prefix_latent)
            if args.paired_prefix:
                full_latent = (
                    full_code * scale + center
                    if normalization is not None
                    else full_code
                )
                if patch_field:
                    full_volume, full_detail, full_patch_field = (
                        codec.decode_with_patch_field(full_latent)
                    )
                else:
                    full_volume, full_detail = decode_geometry(codec, full_latent)
            if (
                retained_assets is not None
                and retained_assets[batch["training_index"].item()]
            ):
                prefix_reference = full_reference = None
                prefix_reference_volume = full_reference_volume = None
                retention_index = batch["training_index"].item()
                reference_codec, reference_head = fallback_models.get(
                    retention_index, (retention_codec, None)
                )
                if reference_head is None:
                    reference_head = retention_mesh_head
                corrections = (None, None)
                guard = {
                    "compact": compact_mesh,
                    "reference_compact": reference_compact_mesh,
                }
                if (
                    args.detail_retention_fallback_replay_weight
                    and retention_index in fallback_models
                ):
                    corrections = tuple(
                        mesh_replay_targets.draw(indices, mask.sum(dim=1))
                        for mask in (present, full_present)
                    )
                    guard["correction_weight"] = (
                        args.detail_retention_fallback_replay_weight
                    )
                if mesh_detail_fine_side:
                    guard["resolution"] = mesh_resolution
                if args.detail_retention_surface_weight:
                    guard["truth_brackets"] = (
                        batch["bracket_points"].to(device),
                        batch["bracket_sdf"].to(device),
                    )
                    guard["truth_surface_weight"] = args.detail_retention_surface_weight
                if reference_head is not None or compact_mesh:
                    guard["reference_mesh_head"] = reference_head
                    guard["mesh_head_points"] = (
                        batch["bracket_points"].to(device).flatten(1, 2)
                    )
                if retention_index in guard_prefixes:
                    if args.detail_retention_sign_weight:
                        guard["guard_points"] = (
                            batch["bracket_points"].to(device).flatten(1, 2)
                        )
                        guard["guard_sign_weight"] = args.detail_retention_sign_weight
                    if args.detail_retention_truth_weight:
                        positive_count = args.stratified_positive_probes
                        sites, _ = probes.draw_stratified(indices, positive_count)
                        guard["truth_probes"] = (sites, positive_count)
                        guard["truth_weight"] = args.detail_retention_truth_weight
                if reference_codec is not None:
                    with torch.no_grad():
                        teacher_prefix_latent, teacher_full_latent = (
                            prefix_latent,
                            full_latent,
                        )
                        if retention_encoder is not None:
                            teacher_prefix_latent = retention_encoder(images, present)
                            teacher_full_latent = retention_encoder(
                                images, full_present
                            )
                            if normalization is not None:
                                teacher_prefix_latent = (
                                    teacher_prefix_latent * scale + center
                                )
                                teacher_full_latent = (
                                    teacher_full_latent * scale + center
                                )
                        teacher_prefix, prefix_reference = decode_geometry(
                            reference_codec, teacher_prefix_latent
                        )
                        teacher_full, full_reference = decode_geometry(
                            reference_codec, teacher_full_latent
                        )
                        if args.tune_retained_decoder:
                            prefix_reference_volume = teacher_prefix
                            full_reference_volume = teacher_full
                retention = 0.5 * (
                    mesh_detail_retention_loss(
                        reconstructed,
                        prefix_detail,
                        mesh_head,
                        args.detail_retention_band,
                        prefix_reference,
                        prefix_reference_volume,
                        correction_replay=corrections[0],
                        **guard,
                    )
                    + mesh_detail_retention_loss(
                        full_volume,
                        full_detail,
                        mesh_head,
                        args.detail_retention_band,
                        full_reference,
                        full_reference_volume,
                        correction_replay=corrections[1],
                        **guard,
                    )
                )
                optimizer.zero_grad(set_to_none=True)
                retention.backward()
                optimizer.step()
                retention_costs.append(retention.detach())
                continue
            loss = volume_loss(reconstructed, target) + args.latent_weight * F.mse_loss(
                code[:, : target_code.shape[1]], target_code
            )
            if args.paired_prefix:
                paired = volume_loss(
                    full_volume, target
                ) + args.latent_weight * F.mse_loss(
                    full_code[:, : target_code.shape[1]], target_code
                )
                loss = 0.5 * (loss + paired)
                paired_costs.append(paired.detach())
            if coefficient_priority is not None:
                active = coefficient_priority[indices]
                if active.any():
                    coefficient = shape_basis_coefficient_loss(
                        code,
                        full_code,
                        target_code,
                        encoder.shape_basis.basis[coefficient_retained:],
                        active,
                    )
                    loss = loss + args.shape_basis_coefficient_weight * coefficient
                    coefficient_costs.append(coefficient.detach())
            if boundary_targets is not None:
                sites, distances = boundary_targets[indices]
                boundary = boundary_grid_loss(reconstructed, sites, distances)
                if args.paired_prefix:
                    boundary = 0.5 * (
                        boundary + boundary_grid_loss(full_volume, sites, distances)
                    )
                loss = loss + args.grid_boundary_weight * boundary
                grid_boundary_costs.append(boundary.detach())
            if probes is not None:
                exact_points, exact_labels = probes.draw(indices)
                prefix_negative_weights = full_negative_weights = None
                if args.photo_background_negative_share:
                    background = photo_background_probes(
                        exact_points,
                        raw_intervals,
                        batch["view_cameras"].to(device),
                        batch["view_dimensions"].to(device),
                        images.shape[-1],
                    )
                    prefix_negative_weights = background_negative_weights(
                        background,
                        exact_labels,
                        present,
                        args.photo_background_negative_share,
                    )
                    full_negative_weights = background_negative_weights(
                        background,
                        exact_labels,
                        full_present,
                        args.photo_background_negative_share,
                    )
                if patch_field:
                    patch_cost = 0.5 * (
                        patch_field_correction_loss(
                            reconstructed,
                            prefix_patch_field,
                            exact_points,
                            exact_labels,
                        )
                        + patch_field_correction_loss(
                            full_volume, full_patch_field, exact_points, exact_labels
                        )
                    )
                    loss = loss + args.patch_field_residual_weight * patch_cost
                    patch_field_costs.append(patch_cost.detach())
                if args.stratified_positive_probes:
                    stratified_points, positive_fraction = probes.draw_stratified(
                        indices, args.stratified_positive_probes
                    )
                prefix_lattice = full_lattice = None
                prefix_field = reconstructed
                if args.mesh_refined_probes:
                    prefix_lattice = refine_training_lattice(
                        mesh_head,
                        reconstructed,
                        mesh_resolution,
                        compact=compact_mesh,
                        detail=prefix_detail,
                    )
                    prefix_field = prefix_lattice[0].unsqueeze(1)
                prefix_probe_lattice = (
                    prefix_lattice if args.deformed_probes or compact_mesh else None
                )
                exact_logits, prefix_overlap_logits = sample_uniform_probe_logits(
                    prefix_field,
                    exact_points,
                    prefix_probe_lattice,
                    args.mesh_uniform_iou_temperature,
                )
                if short_view_teacher is not None and batch_index % 4 == 0:
                    short = present.sum(dim=1) <= 2
                    if short.any():
                        primary, blended = short_view_teacher(
                            images[short, :2], present[short, :2], exact_points[short]
                        )
                        transfer = short_view_teacher_loss(
                            exact_logits[short], primary, blended, exact_labels[short]
                        )
                        loss = loss + args.short_view_teacher_weight * transfer
                        short_view_teacher_costs.append(transfer.detach())
                if args.stratified_positive_probes:
                    prefix_stratified_logits = sample_stratified_probe_logits(
                        prefix_field,
                        stratified_points,
                        prefix_probe_lattice,
                        args.mesh_probe_distance_temperature,
                    )
                    penalty = stratified_probe_loss(
                        prefix_stratified_logits,
                        args.stratified_positive_probes,
                        positive_fraction,
                        hard=args.hard_iou_probes,
                    )
                else:
                    penalty = uniform_probe_loss(
                        exact_logits,
                        exact_labels,
                        hard=args.hard_iou_probes,
                        overlap_logits=prefix_overlap_logits,
                        negative_weights=prefix_negative_weights,
                    )
                if args.paired_prefix:
                    full_field = full_volume
                    if args.mesh_refined_probes:
                        full_lattice = refine_training_lattice(
                            mesh_head,
                            full_volume,
                            mesh_resolution,
                            compact=compact_mesh,
                            detail=full_detail,
                        )
                        full_field = full_lattice[0].unsqueeze(1)
                    full_probe_lattice = (
                        full_lattice if args.deformed_probes or compact_mesh else None
                    )
                    full_logits, full_overlap_logits = sample_uniform_probe_logits(
                        full_field,
                        exact_points,
                        full_probe_lattice,
                        args.mesh_uniform_iou_temperature,
                    )
                    if args.stratified_positive_probes:
                        full_stratified_logits = sample_stratified_probe_logits(
                            full_field,
                            stratified_points,
                            full_probe_lattice,
                            args.mesh_probe_distance_temperature,
                        )
                        full_penalty = stratified_probe_loss(
                            full_stratified_logits,
                            args.stratified_positive_probes,
                            positive_fraction,
                            hard=args.hard_iou_probes,
                        )
                    else:
                        full_penalty = uniform_probe_loss(
                            full_logits,
                            exact_labels,
                            hard=args.hard_iou_probes,
                            overlap_logits=full_overlap_logits,
                            negative_weights=full_negative_weights,
                        )
                    penalty = (penalty + full_penalty) * 0.5
                loss = loss + args.uniform_probe_weight * penalty
                if args.recolor_repair_weight:
                    paired = batch["recolor_pair_present"].nonzero(as_tuple=True)[0]
                    if len(paired):
                        original_images = batch["original_color_images"][paired].to(
                            device
                        )
                        paired = paired.to(device)
                        if frame_for_training:
                            original_images = frame_objects(
                                original_images, full_present[paired]
                            )
                        repair = recolored_mesh_repair_loss(
                            encoder,
                            codec,
                            original_images,
                            (present[paired], full_present[paired]),
                            (exact_logits[paired], full_logits[paired]),
                            exact_points[paired],
                            exact_labels[paired],
                            normalization,
                        )
                        loss = loss + args.recolor_repair_weight * repair
                        recolor_repair_costs.append(repair.detach())
                if args.photo_ray_boundary_weight:
                    prefix_points, prefix_valid = (
                        interval_points[:, :1],
                        interval_valid[:, :1],
                    )
                    prefix_intervals = sample_mesh_lattice(
                        prefix_lattice, prefix_points.flatten(1, -2)
                    ).reshape_as(prefix_valid)
                    full_intervals = sample_mesh_lattice(
                        full_lattice, interval_points.flatten(1, -2)
                    ).reshape_as(interval_valid)
                    interval_boundary = 0.5 * (
                        photo_interval_boundary_loss(prefix_intervals, prefix_valid)
                        + photo_interval_boundary_loss(full_intervals, interval_valid)
                    )
                    loss = loss + args.photo_ray_boundary_weight * interval_boundary
                    photo_ray_boundary_costs.append(interval_boundary.detach())
                if args.photo_ray_thickness_weight:
                    prefix_points = thickness_points[:, :1]
                    prefix_target = thickness_target[:, :1]
                    prefix_logits = sample_mesh_lattice(
                        prefix_lattice, prefix_points.flatten(1, -2)
                    ).reshape(*prefix_target.shape, -1)
                    full_thickness_logits = sample_mesh_lattice(
                        full_lattice, thickness_points.flatten(1, -2)
                    ).reshape(*thickness_target.shape, -1)
                    thickness_loss = 0.5 * (
                        photo_ray_thickness_loss(
                            prefix_logits, prefix_target, thickness_valid[:, :1]
                        )
                        + photo_ray_thickness_loss(
                            full_thickness_logits, thickness_target, thickness_valid
                        )
                    )
                    loss = loss + args.photo_ray_thickness_weight * thickness_loss
                    photo_ray_thickness_costs.append(thickness_loss.detach())
                if gap_targets is not None:
                    gap_points, valid_gaps = gap_targets.select(
                        batch["training_index"], batch["view_indices"], device
                    )
                    prefix_valid = valid_gaps & present[..., None]
                    full_valid = valid_gaps & full_present[..., None]
                    visibility = gap_targets.select_visibility(
                        batch["training_index"], batch["view_indices"], device
                    )
                    if visibility is not None:
                        input_views = batch["view_indices"].to(device)
                        prefix_valid &= gaps_supported_by_photos(
                            visibility, input_views, present
                        )
                        full_valid &= gaps_supported_by_photos(
                            visibility, input_views, full_present
                        )
                        photo_ray_gap_support += torch.stack(
                            (prefix_valid.sum(), full_valid.sum())
                        )
                    gap_loss = 0.5 * (
                        mesh_photo_ray_gap_loss(
                            prefix_lattice,
                            gap_points,
                            prefix_valid,
                            robust=args.photo_ray_gap_robust,
                        )
                        + mesh_photo_ray_gap_loss(
                            full_lattice,
                            gap_points,
                            full_valid,
                            robust=args.photo_ray_gap_robust,
                        )
                    )
                    loss = loss + args.photo_ray_gap_weight * gap_loss
                    photo_ray_gap_costs.append(gap_loss.detach())
                if args.coarse_probe_mass_weight:
                    mass = coarse_probe_mass_loss(
                        exact_logits, exact_points, exact_labels
                    )
                    if args.paired_prefix:
                        mass = (
                            mass
                            + coarse_probe_mass_loss(
                                full_logits, exact_points, exact_labels
                            )
                        ) * 0.5
                    loss = loss + args.coarse_probe_mass_weight * mass
                    coarse_mass_costs.append(mass.detach())
                if args.mesh_probe_lovasz_weight:
                    lovasz = 0.5 * (
                        stratified_probe_lovasz_loss(
                            prefix_stratified_logits,
                            args.stratified_positive_probes,
                            positive_fraction,
                        )
                        + stratified_probe_lovasz_loss(
                            full_stratified_logits,
                            args.stratified_positive_probes,
                            positive_fraction,
                        )
                    )
                    loss = loss + args.mesh_probe_lovasz_weight * lovasz
                    mesh_lovasz_costs.append(lovasz.detach())
                if args.mesh_probe_error_weight:
                    error_fraction = (
                        positive_fraction if args.mesh_probe_error_by_volume else None
                    )
                    error_loss = 0.5 * (
                        stratified_probe_error_loss(
                            prefix_stratified_logits,
                            args.stratified_positive_probes,
                            error_fraction,
                        )
                        + stratified_probe_error_loss(
                            full_stratified_logits,
                            args.stratified_positive_probes,
                            error_fraction,
                        )
                    )
                    loss = loss + args.mesh_probe_error_weight * error_loss
                if mesh_replay_targets is not None:
                    replay_cost = 0.5 * (
                        mesh_error_replay_loss(
                            prefix_lattice,
                            mesh_replay_targets,
                            indices,
                            present,
                            args.mesh_error_replay_margin_distance,
                            args.mesh_error_replay_exterior_priority,
                        )
                        + mesh_error_replay_loss(
                            full_lattice,
                            mesh_replay_targets,
                            indices,
                            full_present,
                            args.mesh_error_replay_margin_distance,
                            args.mesh_error_replay_exterior_priority,
                        )
                    )
                    loss = loss + args.mesh_error_replay_weight * replay_cost
                    mesh_replay_costs.append(replay_cost.detach())
                if mesh_boundary_targets is not None:
                    sites, target_sdf = mesh_boundary_targets.world_points(
                        indices,
                        present.sum(dim=1) if args.mesh_grid_hard_by_view else None,
                    )
                    mesh_boundary = mesh_grid_boundary_loss(
                        prefix_lattice,
                        sites,
                        target_sdf,
                        args.mesh_grid_gradient_scale,
                        args.mesh_grid_local_iou_weight,
                        sdf_logit_scale=args.mesh_grid_sdf_logit_scale,
                        wrong_sign_weight=args.mesh_grid_wrong_sign_weight,
                        wrong_sign_linear_weight=args.mesh_grid_wrong_sign_linear_weight,
                    )
                    if args.paired_prefix:
                        if args.mesh_grid_hard_by_view:
                            sites, target_sdf = mesh_boundary_targets.world_points(
                                indices, full_present.sum(dim=1)
                            )
                        mesh_boundary = 0.5 * (
                            mesh_boundary
                            + mesh_grid_boundary_loss(
                                full_lattice,
                                sites,
                                target_sdf,
                                args.mesh_grid_gradient_scale,
                                args.mesh_grid_local_iou_weight,
                                sdf_logit_scale=args.mesh_grid_sdf_logit_scale,
                                wrong_sign_weight=args.mesh_grid_wrong_sign_weight,
                                wrong_sign_linear_weight=args.mesh_grid_wrong_sign_linear_weight,
                            )
                        )
                    loss = loss + args.mesh_grid_boundary_weight * mesh_boundary
                    mesh_grid_boundary_costs.append(mesh_boundary.detach())
                if mesh_orthographic_targets is not None and (
                    args.mesh_orthographic_weight or args.mesh_thin_interior_weight
                ):
                    rays, expected_thickness, interior = mesh_orthographic_targets.draw(
                        indices
                    )
                    mesh_projection, thin_loss = mesh_orthographic_losses(
                        prefix_lattice, rays, expected_thickness, interior
                    )
                    if args.paired_prefix:
                        full_projection, full_thin_loss = mesh_orthographic_losses(
                            full_lattice, rays, expected_thickness, interior
                        )
                        mesh_projection = (mesh_projection + full_projection) * 0.5
                        thin_loss = (thin_loss + full_thin_loss) * 0.5
                    loss = loss + args.mesh_orthographic_weight * mesh_projection
                    mesh_orthographic_costs.append(mesh_projection.detach())
                    if interior is not None:
                        loss = loss + args.mesh_thin_interior_weight * thin_loss
                        mesh_thin_interior_costs.append(thin_loss.detach())
                if args.mesh_interval_boundary_weight:
                    samples = mesh_interval_targets.draw_boundaries(indices)
                    interval = refined_interval_loss(prefix_lattice, samples)
                    if args.paired_prefix:
                        interval = 0.5 * (
                            interval + refined_interval_loss(full_lattice, samples)
                        )
                    loss = loss + args.mesh_interval_boundary_weight * interval
                    mesh_interval_boundary_costs.append(interval.detach())
                probe_costs.append(penalty.detach())
                if args.optimized_field_weight:
                    with torch.no_grad():
                        teacher_volume = teacher_codec.decode(reference_code)
                        teacher_logits = sample_volume_logits(
                            teacher_volume, exact_points
                        )
                    field_loss = optimized_boundary_loss(
                        exact_logits, teacher_logits, exact_labels
                    )
                    if args.paired_prefix:
                        field_loss = 0.5 * (
                            field_loss
                            + optimized_boundary_loss(
                                full_logits, teacher_logits, exact_labels
                            )
                        )
                    loss = loss + args.optimized_field_weight * field_loss
                    optimized_field_costs.append(field_loss.detach())
                if teacher_mesh_head is not None:
                    with torch.no_grad():
                        teacher_volume, teacher_detail = decode_geometry(
                            teacher_codec, reference_code
                        )
                        teacher_lattice = refine_training_lattice(
                            teacher_mesh_head,
                            teacher_volume,
                            mesh_resolution,
                            compact=compact_mesh,
                            detail=teacher_detail,
                        )
                        teacher_logits = sample_mesh_lattice(
                            teacher_lattice, exact_points
                        )
                        del teacher_volume, teacher_detail, teacher_lattice
                    mesh_repair = optimized_mesh_repair_loss(
                        exact_logits, teacher_logits, exact_labels
                    )
                    if args.paired_prefix:
                        mesh_repair = 0.5 * (
                            mesh_repair
                            + optimized_mesh_repair_loss(
                                full_logits, teacher_logits, exact_labels
                            )
                        )
                    loss = loss + args.optimized_mesh_weight * mesh_repair
                    optimized_mesh_costs.append(mesh_repair.detach())
                if args.local_occupied_weight:
                    occupied_xyz, valid = probes.draw_local_occupied(indices)
                    local = local_occupied_loss(
                        prefix_field,
                        occupied_xyz,
                        valid,
                        prefix_lattice if compact_mesh else None,
                    )
                    if args.paired_prefix:
                        full_local = local_occupied_loss(
                            full_field,
                            occupied_xyz,
                            valid,
                            full_lattice if compact_mesh else None,
                        )
                        local = 0.5 * (local + full_local)
                    loss = loss + args.local_occupied_weight * local
                    local_occupied_costs.append(local.detach())
                if args.hard_empty_weight:
                    allowed = (
                        outside_reference_margin(
                            target, exact_points, args.hard_empty_margin
                        )
                        if args.hard_empty_margin
                        else None
                    )
                    empty_loss = hard_empty_probe_loss(
                        exact_logits, exact_labels, allowed
                    )
                    if args.paired_prefix:
                        empty_loss = 0.5 * (
                            empty_loss
                            + hard_empty_probe_loss(full_logits, exact_labels, allowed)
                        )
                    loss = loss + args.hard_empty_weight * empty_loss
                    hard_empty_costs.append(empty_loss.detach())
                if args.view_evidence_weight and batch_index % 4 == 0:
                    teachers = separate_view_predictions(
                        encoder,
                        codec,
                        images,
                        full_present,
                        exact_points,
                        normalization,
                        encoded_views,
                    )
                    evidence = view_evidence_loss(
                        full_logits, teachers, exact_labels, full_present
                    )
                    subsets = present.sum(dim=1) > 1
                    if subsets.any():
                        subset_loss = view_evidence_loss(
                            exact_logits[subsets],
                            teachers[subsets],
                            exact_labels[subsets],
                            present[subsets],
                        )
                        evidence = (evidence + subset_loss) * 0.5
                    loss = loss + args.view_evidence_weight * evidence
                    view_evidence_costs.append(evidence.detach())
            if args.ray_fusion_weight:
                ray_cost = per_view_ray_loss(
                    ray_evidence, full_present, *geometry_observations
                )
                loss = loss + args.ray_fusion_weight * ray_cost
                ray_fusion_costs.append(ray_cost.detach())
            if args.visible_ray_weight:
                ray_surface, ray_space, background = view_geometry_losses(
                    reconstructed,
                    present,
                    *geometry_observations,
                    lattice=prefix_lattice if args.mesh_visible_rays else None,
                )
                if args.paired_prefix:
                    full_surface, full_space, full_background = view_geometry_losses(
                        full_volume,
                        full_present,
                        *geometry_observations,
                        lattice=full_lattice if args.mesh_visible_rays else None,
                    )
                    ray_surface = (ray_surface + full_surface) * 0.5
                    ray_space = (ray_space + full_space) * 0.5
                    background = (background + full_background) * 0.5
                loss = loss + args.visible_ray_weight * (
                    ray_surface + 0.4 * (ray_space + background)
                )
                ray_surface_costs.append(ray_surface.detach())
                ray_space_costs.append(ray_space.detach())
                background_ray_costs.append(background.detach())
            if args.gate_weight:
                gate_target = exact_labels if args.gate_on_uniform_probes else target
                gate_volume = (
                    exact_logits if args.gate_on_uniform_probes else reconstructed
                )
                gap = view_gate_errors(
                    gate_volume,
                    gate_target,
                    present,
                    args.gate_sharpness,
                    relative_volume=args.gate_relative_volume,
                    incorrect_only=args.gate_incorrect_only,
                    linear_wrong_gradient=args.gate_linear_wrong_gradient,
                )
                if args.paired_prefix:
                    full_gate_volume = (
                        full_logits if args.gate_on_uniform_probes else full_volume
                    )
                    full_gap = view_gate_errors(
                        full_gate_volume,
                        gate_target,
                        full_present,
                        args.gate_sharpness,
                        relative_volume=args.gate_relative_volume,
                        incorrect_only=args.gate_incorrect_only,
                        linear_wrong_gradient=args.gate_linear_wrong_gradient,
                    )
                    gap = paired_view_gate_errors(
                        gap, full_gap, args.paired_secondary_gate_weight
                    )
                loss = loss + args.gate_weight * gap.mean()
            if any(occupancy_margin_weights):
                excess, missing = occupancy_margin_losses(
                    exact_logits, exact_labels, present
                )
                if args.paired_prefix:
                    full_excess, full_missing = occupancy_margin_losses(
                        full_logits, exact_labels, full_present
                    )
                    excess = 0.5 * (excess + full_excess)
                    missing = 0.5 * (missing + full_missing)
                loss = (
                    loss
                    + args.excess_occupancy_weight * excess
                    + args.missing_occupancy_weight * missing
                )
                if args.excess_occupancy_weight:
                    excess_occupancy_costs.append(excess.detach())
                if args.missing_occupancy_weight:
                    missing_occupancy_costs.append(missing.detach())
            if args.local_volume_weight:
                local_volume = local_volume_loss(reconstructed, target)
                if args.paired_prefix:
                    local_volume = 0.5 * (
                        local_volume + local_volume_loss(full_volume, target)
                    )
                loss = loss + args.local_volume_weight * local_volume
                local_volume_costs.append(local_volume.detach())
            if args.orthographic_weight:
                projections = orthographic_loss(reconstructed, target)
                if args.paired_prefix:
                    projections = 0.5 * (
                        projections + orthographic_loss(full_volume, target)
                    )
                loss = loss + args.orthographic_weight * projections
                orthographic_costs.append(projections.detach())
            if args.mass_weight:
                mass = occupancy_mass_loss(reconstructed, target)
                if args.paired_boundary_share:
                    mass = torch.lerp(
                        mass,
                        occupancy_mass_loss(full_volume, target),
                        args.paired_boundary_share,
                    )
                loss = loss + args.mass_weight * mass
            if args.occupancy_distribution_weight:
                distribution = occupancy_distribution_loss(reconstructed, target)
                if args.paired_prefix:
                    distribution = 0.5 * (
                        distribution + occupancy_distribution_loss(full_volume, target)
                    )
                loss = loss + args.occupancy_distribution_weight * distribution
                distribution_costs.append(distribution.detach())
            if args.surface_weight:
                points, sdf = batch["points"].to(device), batch["sdf"].to(device)
                surface_cost = surface_volume_loss(reconstructed, points, sdf)
                if args.paired_boundary_share:
                    surface_cost = torch.lerp(
                        surface_cost,
                        surface_volume_loss(full_volume, points, sdf),
                        args.paired_boundary_share,
                    )
                loss = loss + args.surface_weight * surface_cost
                surface_costs.append(surface_cost.detach())
            if args.surface_brackets:
                points = batch["bracket_points"].to(device)
                bracket_sdf = batch["bracket_sdf"].to(device)
                prefix_sdf = sample_bracket_distances(reconstructed, points)
                bracket = bracket_distance_loss(prefix_sdf, bracket_sdf)
                if args.paired_boundary_share or args.view_transfer_weight:
                    full_sdf = sample_bracket_distances(full_volume, points)
                if args.paired_boundary_share:
                    bracket = torch.lerp(
                        bracket,
                        bracket_distance_loss(full_sdf, bracket_sdf),
                        args.paired_boundary_share,
                    )
                if args.view_transfer_weight:
                    if args.view_transfer_on_mesh:
                        flat_brackets = points.flatten(1, 2)
                        prefix_transfer = mesh_signed_distance(
                            prefix_lattice, flat_brackets
                        )
                        full_transfer = mesh_signed_distance(
                            full_lattice, flat_brackets
                        )
                        transfer = bracket_transfer_loss(
                            prefix_transfer.reshape_as(bracket_sdf),
                            full_transfer.reshape_as(bracket_sdf),
                            bracket_sdf,
                        )
                    else:
                        transfer = bracket_transfer_loss(
                            prefix_sdf, full_sdf, bracket_sdf
                        )
                    loss = loss + args.view_transfer_weight * transfer
                    transfer_costs.append(transfer.detach())
                if args.refined_bracket_share:
                    if args.deformed_brackets or compact_mesh:
                        bracket_loss = (
                            mesh_distance_bracket_loss
                            if args.mesh_normalized_brackets
                            else mesh_bracket_loss
                        )
                        prefix_input, full_input = prefix_lattice, full_lattice
                    else:
                        bracket_loss = surface_bracket_loss
                        prefix_input, full_input = prefix_field, full_field
                    refined = bracket_loss(prefix_input, points, bracket_sdf)
                    if args.paired_boundary_share:
                        refined = torch.lerp(
                            refined,
                            bracket_loss(full_input, points, bracket_sdf),
                            args.paired_boundary_share,
                        )
                    bracket = torch.lerp(bracket, refined, args.refined_bracket_share)
                    refined_bracket_costs.append(refined.detach())
                loss = loss + args.bracket_weight * bracket
                bracket_costs.append(bracket.detach())
                if args.surface_normal_weight:
                    normal = surface_normal_loss(reconstructed, points, bracket_sdf)
                    if args.paired_boundary_share:
                        normal = torch.lerp(
                            normal,
                            surface_normal_loss(full_volume, points, bracket_sdf),
                            args.paired_boundary_share,
                        )
                    loss = loss + args.surface_normal_weight * normal
                    normal_costs.append(normal.detach())
                if args.mesh_surface_normal_weight:
                    normal = mesh_surface_normal_loss(
                        prefix_lattice,
                        points,
                        bracket_sdf,
                        args.mesh_surface_gradient_scale,
                    )
                    if args.paired_boundary_share:
                        normal = torch.lerp(
                            normal,
                            mesh_surface_normal_loss(
                                full_lattice,
                                points,
                                bracket_sdf,
                                args.mesh_surface_gradient_scale,
                            ),
                            args.paired_boundary_share,
                        )
                    loss = loss + args.mesh_surface_normal_weight * normal
                    mesh_normal_costs.append(normal.detach())
            if args.tune_decoder:
                loss = loss + 0.15 * volume_loss(codec.decode(reference_code), target)
            if mesh_head is not None:
                surface = batch["surface"].to(device)
                normals = (
                    match_surface_normals(surface[:, :384], points, bracket_sdf)
                    if args.mesh_surface_local_planes
                    else None
                )
                mesh_cost = mesh_surface_loss(
                    mesh_head,
                    reconstructed,
                    surface,
                    384,
                    lattice=prefix_lattice if args.mesh_refined_probes else None,
                    target_normals=normals,
                )
                if args.paired_prefix:
                    mesh_cost = 0.5 * (
                        mesh_cost
                        + mesh_surface_loss(
                            mesh_head,
                            full_volume,
                            surface,
                            384,
                            lattice=full_lattice if args.mesh_refined_probes else None,
                            target_normals=normals,
                        )
                    )
                loss = loss + args.mesh_surface_weight * mesh_cost
                mesh_costs.append(mesh_cost.detach())
            if args.view_elevation_weight:
                # camera_targets stores cos(yaw), sin(yaw), then elevation in radians.
                expected = batch["view_cameras"].to(device)[full_present][:, 2]
                predicted = encoder.predict_elevation(match_features)
                error = F.smooth_l1_loss(
                    predicted, expected / (torch.pi / 2), beta=0.15
                )
                loss = loss + args.view_elevation_weight * error
                elevation_errors.append(
                    (predicted.detach() * 90 - expected.rad2deg()).abs().mean()
                )
            if depth_head is not None:
                loss = loss + 0.35 * mask_cost + 0.6 * depth_cost
                depth_costs.append(depth_cost.detach())
                mask_costs.append(mask_cost.detach())
            if args.surface_map_targets:
                loss = loss + 0.65 * position_cost + 0.25 * visibility_cost
                if args.surface_lift_camera_coordinates:
                    loss = loss + 0.2 * pose_cost
                position_costs.append(position_cost.detach())
                visibility_costs.append(visibility_cost.detach())
            if match_head is not None:
                if not args.paired_prefix:
                    _, match_features = encoder(
                        images, full_present, return_features=True
                    )
                match_cost = correspondence_loss(
                    match_head(match_features), surface_maps, full_present
                )
                loss = loss + args.photo_match_weight * match_cost
                correspondence_costs.append(match_cost.detach())
                if location_head is not None:
                    locations = surface_prediction_maps(location_head(match_features))
                    position, visibility = surface_map_loss(
                        locations, surface_maps[full_present]
                    )
                    loss = loss + args.photo_location_weight * (
                        position + 0.4 * visibility
                    )
                    location_costs.append(position.detach())
                    location_visibility_costs.append(visibility.detach())
                if view_depth_head is not None:
                    cameras = batch["view_cameras"].to(device)[full_present]
                    expected_depth = visible_camera_depth(
                        surface_maps[full_present], cameras
                    )
                    depth_prediction = view_depth_head(match_features)
                    foreground, metric_depth = image_geometry_loss(
                        depth_prediction, expected_depth
                    )
                    relative = relative_depth_loss(depth_prediction, expected_depth)
                    loss = loss + args.view_depth_weight * (
                        0.35 * foreground + 0.6 * metric_depth + 0.6 * relative
                    )
                    view_depth_costs.append(metric_depth.detach())
                    relative_depth_costs.append(relative.detach())
            if args.photo_ray_interval_weight:
                if auxiliary_ray_head is not None:
                    ray_intervals = auxiliary_ray_head(match_features)
                ray_cost = photo_ray_interval_loss(
                    ray_intervals, surface_maps[full_present]
                )
                loss = loss + args.photo_ray_interval_weight * ray_cost
                photo_ray_interval_costs.append(ray_cost.detach())
            if patch_generator is not None:
                patch_cost = (short_patch.loss() + full_patch.loss()) / 2
                loss = loss + args.patch_correspondence_weight * patch_cost
                patch_correspondence_costs.append(patch_cost.detach())
            if fine_patch_generator is not None:
                fine_cost = (fine_short_patch.loss() + fine_full_patch.loss()) / 2
                loss += args.patch_field_fine_correspondence_weight * fine_cost
                fine_correspondence_costs.append(fine_cost.detach())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if curriculum is not None:
                if args.adaptive_prefix_stratified:
                    measured = stratified_probe_iou(
                        prefix_stratified_logits.detach(),
                        args.stratified_positive_probes,
                        positive_fraction,
                    )
                else:
                    measured = (
                        iou(reconstructed.detach(), target)
                        if probes is None
                        else iou(exact_logits.detach(), exact_labels)
                    )
                curriculum.observe(indices, present.sum(dim=1), measured)
                if args.hard_asset_replay:
                    if args.adaptive_prefix_stratified:
                        full_measured = stratified_probe_iou(
                            full_stratified_logits.detach(),
                            args.stratified_positive_probes,
                            positive_fraction,
                        )
                    else:
                        full_measured = (
                            iou(full_volume.detach(), target)
                            if probes is None
                            else iou(full_logits.detach(), exact_labels)
                        )
                    curriculum.observe_full(indices, full_measured)
            costs.append(float(loss.detach()))
        if (
            args.interleave_training_replay
            or epoch == 0
            or (epoch + 1) % 10 == 0
            or epoch + 1 == args.image_epochs
        ):
            metrics = {"epoch": epoch + 1, "loss": float(np.mean(costs))}
            if retention_costs:
                key = (
                    "retention_loss"
                    if args.detail_retention_sign_weight
                    or args.detail_retention_truth_weight
                    or args.detail_retention_surface_weight
                    else "retained_mesh_detail_mse"
                )
                metrics[key] = float(torch.stack(retention_costs).mean())
            if mesh_costs:
                metrics["mesh_surface_chamfer_squared"] = float(
                    torch.stack(mesh_costs).mean()
                )
            if elevation_errors:
                metrics["view_elevation_mae_degrees"] = float(
                    torch.stack(elevation_errors).mean()
                )
            if depth_head is not None:
                metrics["depth_smooth_l1"] = float(torch.stack(depth_costs).mean())
                metrics["mask_bce"] = float(torch.stack(mask_costs).mean())
            if surface_costs:
                metrics["surface"] = float(torch.stack(surface_costs).mean())
            if args.surface_lift_teacher_share:
                metrics["visible_teacher_share"] = teacher_share
                metrics["visible_teacher_views"] = (
                    int(torch.stack(teacher_counts).sum()) if teacher_counts else 0
                )
            if surface_pose_costs:
                metrics["visible_pose_loss"] = float(
                    torch.stack(surface_pose_costs).mean()
                )
            if position_costs:
                metrics["visible_xyz"] = float(torch.stack(position_costs).mean())
                metrics["visibility"] = float(torch.stack(visibility_costs).mean())
            if bracket_costs:
                metrics["surface_brackets"] = float(torch.stack(bracket_costs).mean())
            if refined_bracket_costs:
                metrics["refined_surface_brackets"] = float(
                    torch.stack(refined_bracket_costs).mean()
                )
            if normal_costs:
                metrics["surface_normal"] = float(torch.stack(normal_costs).mean())
            if mesh_normal_costs:
                metrics["mesh_surface_normal"] = float(
                    torch.stack(mesh_normal_costs).mean()
                )
            if paired_costs:
                metrics["full_view_pair"] = float(torch.stack(paired_costs).mean())
            if coefficient_costs:
                metrics["new_shape_coefficients"] = float(
                    torch.stack(coefficient_costs).mean()
                )
            if correspondence_costs:
                metrics["photo_matches"] = float(
                    torch.stack(correspondence_costs).mean()
                )
            if curriculum is not None:
                metrics["prefix_exposures"] = curriculum.exposures.tolist()
            if args.hard_asset_replay or scheduled_replay is not None:
                metrics["replayed_assets"] = len(replay)
            if args.interleave_training_replay:
                metrics["interleaved_training_examples"] = len(examples) + len(replay)
                metrics["interleaved_training_batches"] = len(loader)
            if local_volume_costs:
                metrics["local_volume"] = float(torch.stack(local_volume_costs).mean())
            if excess_occupancy_costs:
                metrics["excess_occupancy"] = float(
                    torch.stack(excess_occupancy_costs).mean()
                )
            if missing_occupancy_costs:
                metrics["missing_occupancy"] = float(
                    torch.stack(missing_occupancy_costs).mean()
                )
            if coarse_mass_costs:
                metrics["coarse_probe_mass_loss"] = float(
                    torch.stack(coarse_mass_costs).mean()
                )
            if orthographic_costs:
                metrics["orthographic_loss"] = float(
                    torch.stack(orthographic_costs).mean()
                )
            if distribution_costs:
                metrics["occupancy_distribution_loss"] = float(
                    torch.stack(distribution_costs).mean()
                )
            if mesh_orthographic_costs:
                metrics["mesh_orthographic_loss"] = float(
                    torch.stack(mesh_orthographic_costs).mean()
                )
            if mesh_thin_interior_costs:
                metrics["mesh_thin_interior_loss"] = float(
                    torch.stack(mesh_thin_interior_costs).mean()
                )
            if mesh_interval_boundary_costs:
                metrics["mesh_interval_boundary_loss"] = float(
                    torch.stack(mesh_interval_boundary_costs).mean()
                )
            if transfer_costs:
                metrics["view_boundary_transfer"] = float(
                    torch.stack(transfer_costs).mean()
                )
            if probe_costs:
                metrics["exact_uniform_probe_loss"] = float(
                    torch.stack(probe_costs).mean()
                )
            if recolor_repair_costs:
                metrics["recolor_repair_loss"] = float(
                    torch.stack(recolor_repair_costs).mean()
                )
            if grid_boundary_costs:
                metrics["grid_boundary_loss"] = float(
                    torch.stack(grid_boundary_costs).mean()
                )
            if mesh_grid_boundary_costs:
                metrics["mesh_grid_boundary_loss"] = float(
                    torch.stack(mesh_grid_boundary_costs).mean()
                )
            if mesh_replay_costs:
                metrics["mesh_error_replay_loss"] = float(
                    torch.stack(mesh_replay_costs).mean()
                )
            if mesh_lovasz_costs:
                metrics["mesh_probe_lovasz_loss"] = float(
                    torch.stack(mesh_lovasz_costs).mean()
                )
            if local_occupied_costs:
                metrics["local_occupied_loss"] = float(
                    torch.stack(local_occupied_costs).mean()
                )
            if hard_empty_costs:
                metrics["hard_empty_probe_loss"] = float(
                    torch.stack(hard_empty_costs).mean()
                )
            if view_depth_costs:
                metrics["camera_depth_loss"] = float(
                    torch.stack(view_depth_costs).mean()
                )
                metrics["camera_relative_depth_loss"] = float(
                    torch.stack(relative_depth_costs).mean()
                )
            if photo_ray_interval_costs:
                metrics["photo_ray_interval_loss"] = float(
                    torch.stack(photo_ray_interval_costs).mean()
                )
            if patch_correspondence_costs:
                metrics["patch_correspondence_loss"] = float(
                    torch.stack(patch_correspondence_costs).mean()
                )
            if fine_correspondence_costs:
                metrics["patch_field_fine_correspondence_loss"] = float(
                    torch.stack(fine_correspondence_costs).mean()
                )
            if patch_field_costs:
                metrics["patch_field_residual_loss"] = float(
                    torch.stack(patch_field_costs).mean()
                )
            if photo_ray_boundary_costs:
                metrics["photo_ray_boundary_loss"] = float(
                    torch.stack(photo_ray_boundary_costs).mean()
                )
            if photo_ray_thickness_costs:
                metrics["photo_ray_thickness_loss"] = float(
                    torch.stack(photo_ray_thickness_costs).mean()
                )
            if photo_ray_gap_costs:
                metrics["photo_ray_gap_loss"] = float(
                    torch.stack(photo_ray_gap_costs).mean()
                )
            if photo_ray_gap_support is not None:
                metrics["photo_ray_gap_visible_samples"] = (
                    photo_ray_gap_support.tolist()
                )
            if optimized_field_costs:
                metrics["optimized_boundary_loss"] = float(
                    torch.stack(optimized_field_costs).mean()
                )
            if optimized_mesh_costs:
                metrics["optimized_mesh_repair_loss"] = float(
                    torch.stack(optimized_mesh_costs).mean()
                )
            if view_evidence_costs:
                metrics["view_evidence_loss"] = float(
                    torch.stack(view_evidence_costs).mean()
                )
            if short_view_teacher_costs:
                metrics["short_view_teacher_loss"] = float(
                    torch.stack(short_view_teacher_costs).mean()
                )
            if ray_surface_costs:
                metrics["ray_surface_loss"] = float(
                    torch.stack(ray_surface_costs).mean()
                )
                metrics["ray_free_space_loss"] = float(
                    torch.stack(ray_space_costs).mean()
                )
                metrics["background_ray_loss"] = float(
                    torch.stack(background_ray_costs).mean()
                )
            if ray_fusion_costs:
                metrics["per_view_ray_evidence_loss"] = float(
                    torch.stack(ray_fusion_costs).mean()
                )
            if location_costs:
                metrics["photo_canonical_position"] = float(
                    torch.stack(location_costs).mean()
                )
                metrics["photo_canonical_visibility"] = float(
                    torch.stack(location_visibility_costs).mean()
                )
            print(
                json.dumps(metrics),
                flush=True,
            )
        if epoch + 1 in args.save_image_epochs:
            save_image_checkpoint(args.output / f"model-epoch{epoch + 1:04d}.pt")
    save_image_checkpoint(args.output / "model.pt")
    image_scores = None
    if not args.skip_image_assessment:
        sources = {
            row["digest"]: Path(row["path"])
            for row in json.loads((args.dataset / "preparation.json").read_text())[
                "sources"
            ]
        }
        fresh = {
            split: FreshViews(rows, sources, labels, manifest)
            for split, rows in by_split.items()
        }
        image_scores = assess(
            codec,
            encoder.eval(),
            fresh,
            device,
            side,
            args.batch_size,
            normalization,
            args.view_counts,
            args.object_frame,
        )
    report = {
        "geometry_grid": [side] * 3,
        "geometry_parameters": geometry_parameter_count,
        "mesh_spatial_basis_shape": list(mesh_head.spatial_basis.basis.shape)
        if mesh_head is not None and mesh_head.spatial_basis is not None
        else None,
        "image_projection_width": projection_width,
        "frame_context": args.frame_context,
        "single_view_context": single_view_context,
        "decoder_context_depth": context_depth,
        "decoder_mesh_detail": decoder_mesh_detail,
        "decoder_mesh_detail_context": decoder_mesh_detail_context,
        "decoder_mesh_detail_coarse_depth": mesh_detail_coarse_depth,
        "decoder_mesh_detail_fine_z": mesh_detail_fine_z,
        "decoder_mesh_detail_local_depth": mesh_detail_local_depth,
        "decoder_mesh_detail_fine_side": mesh_detail_fine_side,
        "decoder_mesh_detail_fine_context": mesh_detail_fine_context,
        "decoder_mesh_detail_fine_context_depth": fine_context_depth,
        "decoder_mesh_compact_features": mesh_compact_features,
        "compact_decoder_context": compact_decoder_context,
        "decoder_mesh_detail_only_training": args.decoder_mesh_detail_only,
        "tuned_retained_decoder": args.tune_retained_decoder,
        "retained_image_projection_lr_ratio": args.retained_image_projection_lr_ratio,
        "retained_mesh_head_lr_ratio": args.retained_mesh_head_lr_ratio,
        "retained_image_detail_lr_ratio": args.retained_image_detail_lr_ratio,
        "retained_image_features_lr_ratio": args.retained_image_features_lr_ratio,
        "detail_retention_fallback_reports": [
            str(path) for path in args.detail_retention_fallback_report
        ],
        "detail_retention_guard_margin": args.detail_retention_guard_margin,
        "detail_retention_all_guard_prefixes": args.detail_retention_all_guard_prefixes,
        "detail_retention_guard_hard_single": args.detail_retention_guard_hard_single,
        "detail_retention_paired_probes": args.detail_retention_paired_probes,
        "detail_retention_sign_weight": args.detail_retention_sign_weight,
        "detail_retention_truth_weight": args.detail_retention_truth_weight,
        "detail_retention_fallback_replay_weight": args.detail_retention_fallback_replay_weight,
        "detail_retention_surface_weight": args.detail_retention_surface_weight,
        "retained_assets": sum(retained_assets)
        if retained_assets is not None
        else None,
        "detail_retention_band": args.detail_retention_band,
        "mesh_probe_error_weight": args.mesh_probe_error_weight,
        "mesh_probe_error_by_volume": args.mesh_probe_error_by_volume,
        "mesh_probe_lovasz_weight": args.mesh_probe_lovasz_weight,
        "mesh_error_replay_weight": args.mesh_error_replay_weight,
        "mesh_error_replay_margin_distance": args.mesh_error_replay_margin_distance,
        "mesh_error_replay_exterior_priority": args.mesh_error_replay_exterior_priority,
        "mesh_error_replay_sha256": file_digest(args.mesh_error_replay)
        if args.mesh_error_replay
        else None,
        "mesh_probe_distance_temperature": args.mesh_probe_distance_temperature,
        "fine_image_grid": args.fine_image_grid,
        "fine_image_token_side": fine_image_token_side,
        "optimized_latent_targets": str(args.optimized_latent_targets)
        if args.optimized_latent_targets
        else None,
        "reference_containment": CONTAINMENT_METHOD,
        "training_view_count_cycle": args.view_count_cycle,
        "fixed_training_examples": args.fixed_training_examples,
        "resample_fixed_supervision": args.resample_fixed_supervision,
        "mixed_training_views": args.mix_training_views,
        "mixed_view_epoch_offset": args.mixed_view_epoch_offset,
        "spread_resampled_views": args.spread_resampled_views,
        "cover_resampled_prefixes": args.cover_resampled_prefixes,
        "cover_resampled_groups": args.cover_resampled_groups,
        "fixed_appearance_manifest_sha256": file_digest(
            args.fixed_appearance_cache / "manifest.json"
        )
        if args.fixed_appearance_cache is not None
        else None,
        "base_color_view_manifest_sha256": file_digest(
            args.base_color_view_cache / "manifest.json"
        )
        if args.base_color_view_cache is not None
        else None,
        "recolored_shape_views": args.recolored_shape_views,
        "recolor_repair_weight": args.recolor_repair_weight,
        "paired_prefix_training": args.paired_prefix,
        "patch_only_training": args.patch_only,
        "shape_basis_only_training": args.shape_basis_only,
        "learned_shape_basis": args.learn_shape_basis,
        "super_grid_only_training": args.super_grid_only,
        "ray_patch_input": args.ray_patch_input,
        "shape_basis": shape_basis_stats,
        "adaptive_prefix_training": args.adaptive_prefix,
        "adaptive_prefix_stratified": args.adaptive_prefix_stratified,
        "adaptive_prefix_temperature": args.adaptive_prefix_temperature,
        "hard_asset_replay": args.hard_asset_replay,
        "interleave_training_replay": args.interleave_training_replay,
        "training_replay_schedule_sha256": file_digest(args.training_replay_schedule)
        if args.training_replay_schedule
        else None,
        "short_prefix_share": args.short_prefix_share,
        "short_prefix_counts": args.short_prefix_counts,
        "balance_prefix_elevation": args.balance_prefix_elevation,
        "prefix_exposures": curriculum.exposures.tolist()
        if curriculum is not None
        else None,
        "codec_adaptation_epochs": args.codec_adaptation_epochs,
        "decoder_lr_ratio": args.decoder_lr_ratio if args.tune_decoder else None,
        "codec": codec_scores,
        "image_to_codec": image_scores,
        "geometry_weighted_bridge_mse": bridge_error,
        "geometry_loss_weights": {
            "surface": args.surface_weight,
            "view_gate": args.gate_weight,
            "paired_secondary_gate_weight": args.paired_secondary_gate_weight,
            "excess_occupancy": args.excess_occupancy_weight,
            "missing_occupancy": args.missing_occupancy_weight,
            "occupancy_mass": args.mass_weight,
            "surface_brackets": args.bracket_weight if args.surface_brackets else 0,
            "refined_bracket_share": args.refined_bracket_share,
            "deformed_brackets": args.deformed_brackets,
            "mesh_normalized_brackets": args.mesh_normalized_brackets,
            "deformed_probes": args.deformed_probes,
            "hard_iou_probes": args.hard_iou_probes,
            "mesh_uniform_iou_temperature": args.mesh_uniform_iou_temperature,
            "grid_boundary": args.grid_boundary_weight
            if boundary_targets is not None
            else 0,
            "mesh_grid_boundary": args.mesh_grid_boundary_weight
            if mesh_boundary_targets is not None
            else 0,
            "mesh_grid_target_resolution": mesh_target_resolution
            if mesh_boundary_targets is not None
            else None,
            "train_compact_correction_only": args.train_compact_correction_only,
            "train_mesh_metric_offset_only": args.train_mesh_metric_offset_only,
            "mesh_grid_gradient_scale": args.mesh_grid_gradient_scale,
            "mesh_grid_boundary_samples": args.mesh_grid_boundary_samples,
            "mesh_grid_spatial_bins": args.mesh_grid_spatial_bins,
            "mesh_grid_hard_sites": str(args.mesh_grid_hard_sites)
            if args.mesh_grid_hard_sites
            else None,
            "mesh_grid_hard_by_view": args.mesh_grid_hard_by_view,
            "mesh_grid_sdf_logit_scale": args.mesh_grid_sdf_logit_scale,
            "mesh_grid_local_iou": args.mesh_grid_local_iou_weight,
            "mesh_grid_wrong_sign": args.mesh_grid_wrong_sign_weight,
            "mesh_grid_wrong_sign_linear": args.mesh_grid_wrong_sign_linear_weight,
            "surface_normals": args.surface_normal_weight,
            "mesh_surface_normals": args.mesh_surface_normal_weight,
            "mesh_surface_gradient_scale": args.mesh_surface_gradient_scale,
            "latent": args.latent_weight,
            "shape_basis_coefficients": args.shape_basis_coefficient_weight,
            "gate_sharpness": args.gate_sharpness,
            "gate_on_uniform_probes": args.gate_on_uniform_probes,
            "gate_relative_volume": args.gate_relative_volume,
            "gate_incorrect_only": args.gate_incorrect_only,
            "gate_linear_wrong_gradient": args.gate_linear_wrong_gradient,
            "photo_matches": args.photo_match_weight if args.photo_match_targets else 0,
            "photo_locations": args.photo_location_weight,
            "photo_ray_intervals": args.photo_ray_interval_weight,
            "photo_background_negative_share": args.photo_background_negative_share,
            "patch_correspondence": args.patch_correspondence_weight,
            "patch_correspondence_full_image_share": args.patch_correspondence_full_image_share,
            "patch_field_residual": args.patch_field_residual_weight,
            "patch_field_fine_correspondence": args.patch_field_fine_correspondence_weight,
            "photo_ray_boundaries": args.photo_ray_boundary_weight,
            "photo_ray_thickness": args.photo_ray_thickness_weight,
            "photo_ray_gaps": args.photo_ray_gap_weight,
            "photo_ray_gap_robust": args.photo_ray_gap_robust,
            "photo_ray_gap_visibility": (
                str(args.photo_ray_gap_visibility)
                if args.photo_ray_gap_visibility
                else None
            ),
            "view_depth": args.view_depth_weight,
            "mesh_surface": args.mesh_surface_weight,
            **(
                {"mesh_surface_local_planes": True}
                if args.mesh_surface_local_planes
                else {}
            ),
            "mesh_subvoxel_correction": mesh_head is not None
            and mesh_head.subvoxel is not None,
            "mesh_metric_offset": mesh_head is not None
            and mesh_head.metric_offset is not None,
            "mesh_compact_correction": mesh_head is not None
            and mesh_head.compact_correction is not None,
            "mesh_refined_probes": args.mesh_refined_probes,
            "mesh_coarse_displacement": args.mesh_coarse_displacement,
            "mesh_training_resolution": mesh_resolution,
            "mesh_compact_bounds": compact_mesh,
            "mesh_thin_axis_bounds": thin_axis_bounds,
            "view_elevation": args.view_elevation_weight,
            "local_volume": args.local_volume_weight,
            "coarse_probe_mass": args.coarse_probe_mass_weight,
            "orthographic": args.orthographic_weight,
            "occupancy_distribution": args.occupancy_distribution_weight,
            "mesh_orthographic": args.mesh_orthographic_weight
            if mesh_orthographic_targets is not None
            else 0,
            "mesh_thin_interior": args.mesh_thin_interior_weight,
            "mesh_interval_boundary": args.mesh_interval_boundary_weight,
            **(
                {"mesh_ray_profile_balance_sides": True}
                if args.mesh_ray_profile_balance_sides
                else {}
            ),
            **(
                {"mesh_paired_ray_profiles": True}
                if args.mesh_paired_ray_profiles
                else {}
            ),
            "mesh_full_ray_targets": str(args.mesh_full_ray_targets)
            if args.mesh_full_ray_targets
            else None,
            "mesh_thin_brackets": args.mesh_thin_brackets,
            "paired_boundary_share": args.paired_boundary_share,
            "view_transfer": args.view_transfer_weight,
            "view_transfer_on_mesh": args.view_transfer_on_mesh,
            "uniform_probes": args.uniform_probe_weight if probes is not None else None,
            "stratified_positive_probes": args.stratified_positive_probes,
            "stratified_interior_probes": (
                str(args.stratified_interior_probes)
                if args.stratified_interior_probes
                else None
            ),
            "local_occupied": args.local_occupied_weight,
            "hard_empty_probes": args.hard_empty_weight,
            "hard_empty_margin": args.hard_empty_margin,
            "optimized_field": args.optimized_field_weight,
            "optimized_mesh": args.optimized_mesh_weight,
            "view_evidence": args.view_evidence_weight,
            "short_view_teacher": args.short_view_teacher_weight,
            "short_view_teacher_sha256": file_digest(args.short_view_teacher)
            if args.short_view_teacher is not None
            else None,
            "visible_rays": args.visible_ray_weight,
            "mesh_visible_rays": args.mesh_visible_rays,
            "per_view_ray_evidence": args.ray_fusion_weight,
        },
    }
    if args.tune_decoder:
        report["codec_after_tuning"] = assess(
            codec, None, volumes, device, side, args.batch_size
        )
    print(json.dumps(report, indent=2), flush=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
