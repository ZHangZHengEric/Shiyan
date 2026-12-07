"""Learn to place visible image evidence in the canonical shape field."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from shiyan.three_d.camera import camera_frame


def surface_coordinate_head():
    return nn.Sequential(
        nn.Conv2d(96, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, 4, 1)
    )


def surface_prediction_maps(raw):
    return torch.cat((raw[:, :3].tanh(), raw[:, 3:]), dim=1)


@dataclass(frozen=True)
class CameraSurfacePrediction:
    world: torch.Tensor
    local_xyz: torch.Tensor
    pose: torch.Tensor


def surface_camera_axes(poses):
    _, forward, right, up = camera_frame(poses)
    return torch.stack((right, up, forward), dim=1)


class SurfaceLift(nn.Module):
    def __init__(
        self, side, view_context=False, evidence_factor=1, camera_coordinates=False
    ):
        super().__init__()
        self.side = side
        self.evidence_factor = evidence_factor
        self.evidence_side = side * evidence_factor
        self.coordinates = surface_coordinate_head()
        self.view_context = None
        if view_context:
            self.view_context = nn.Sequential(
                nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(96 * 4, 96)
            )
            nn.init.zeros_(self.view_context[-1].weight)
            nn.init.zeros_(self.view_context[-1].bias)
        self.camera_pose = None
        if camera_coordinates:
            self.camera_pose = nn.Sequential(
                nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(96 * 4, 8)
            )
            nn.init.zeros_(self.camera_pose[-1].weight)
            nn.init.zeros_(self.camera_pose[-1].bias)
            with torch.no_grad():
                self.camera_pose[-1].bias[0] = 1
        self.evidence = nn.Conv2d(96, 8, 1)
        self.refine = nn.Sequential(
            nn.Conv3d(9, 24, 3, padding=1), nn.GELU(), nn.Conv3d(24, 32, 1)
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
        self.register_buffer(
            "corners",
            torch.cartesian_prod(*(torch.arange(2) for _ in range(3))),
            persistent=False,
        )

    def forward(self, features, present, *, teacher=None):
        position_features = features
        if self.view_context is not None:
            position_features = features + self.view_context(features)[..., None, None]
        raw = self.coordinates(position_features)
        maps = surface_prediction_maps(raw)
        xyz, confidence = maps[:, :3], raw[:, 3].sigmoid()
        prediction = maps
        if self.camera_pose is not None:
            pose = self.camera_pose(features)
            axes = surface_camera_axes(pose)
            local_xyz = xyz
            xyz = torch.einsum("bji,bjhw->bihw", axes, local_xyz).clamp(-1, 1)
            prediction = CameraSurfacePrediction(
                torch.cat((xyz, maps[:, 3:]), dim=1), local_xyz, pose
            )
        if teacher is not None:
            target, use_target = teacher
            xyz = torch.where(use_target[:, None, None, None], target[:, :3], xyz)
            confidence = torch.where(
                use_target[:, None, None], target[:, 3], confidence
            )
        correction = self.lift_visible(features, present, xyz, confidence)
        return correction, prediction

    def lift_visible(self, features, present, xyz, confidence):
        grid = xyz.moveaxis(1, -1).reshape(-1, 3)
        grid = (grid + 1) * ((self.evidence_side - 1) / 2)
        base = grid.floor().long().clamp(0, self.evidence_side - 2)
        fraction = grid - base
        corners = self.corners[None]
        weights = torch.where(corners.bool(), fraction[:, None], 1 - fraction[:, None])
        weights = weights.prod(dim=-1) * confidence.reshape(-1, 1)
        coordinates = base[:, None] + corners
        voxel = (
            coordinates[..., 0] * self.evidence_side**2
            + coordinates[..., 1] * self.evidence_side
            + coordinates[..., 2]
        )
        groups = torch.where(present)[0].repeat_interleave(
            features.shape[-2] * features.shape[-1]
        )
        indices = voxel + groups[:, None] * self.evidence_side**3
        values = self.evidence(features).moveaxis(1, -1).reshape(len(grid), 8)
        weighted = torch.cat((values, torch.ones_like(values[:, :1])), dim=-1)
        weighted = weighted[:, None] * weights[..., None]
        scene = values.new_zeros((len(present) * self.evidence_side**3, 9))
        scene.index_add_(0, indices.flatten(), weighted.reshape(-1, 9))
        appearance, mass = scene[:, :8], scene[:, 8:]
        features = torch.cat((appearance / mass.clamp_min(1e-4), mass.log1p()), dim=-1)
        volume = features.view(
            len(present), self.evidence_side, self.evidence_side, self.evidence_side, 9
        )
        correction = self.refine(volume.moveaxis(-1, 1))
        if self.evidence_factor > 1:
            correction = F.avg_pool3d(correction, self.evidence_factor)
        return correction


def surface_map_loss(prediction, target):
    expected = target[:, 3:4]
    foreground = expected.sum()
    segmentation = F.binary_cross_entropy_with_logits(prediction[:, 3:4], expected)
    distance = F.smooth_l1_loss(
        prediction[:, :3], target[:, :3], beta=0.04, reduction="none"
    )
    position = (distance * expected).sum() / (3 * foreground).clamp_min(1)
    return position, segmentation


def camera_surface_loss(prediction, target, poses):
    axes = surface_camera_axes(poses)
    local_xyz = torch.einsum("bij,bjhw->bihw", axes, target[:, :3])
    mask = target[:, 3:4]
    local_error = F.smooth_l1_loss(
        prediction.local_xyz, local_xyz, beta=0.04, reduction="none"
    )
    local_cost = (local_error * mask).sum() / (3 * mask.sum()).clamp_min(1)
    predicted_heading = F.normalize(prediction.pose[:, :2], dim=-1, eps=1e-5)
    true_heading = F.normalize(poses[:, :2], dim=-1, eps=1e-5)
    pose_cost = F.smooth_l1_loss(predicted_heading, true_heading, beta=0.1)
    pose_cost = pose_cost + F.smooth_l1_loss(
        prediction.pose[:, 2:], poses[:, 2:], beta=0.1
    )
    return local_cost, pose_cost
