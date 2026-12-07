"""Fuse independently decoded image evidence in the shared 3D frame."""

import torch
from torch import nn
from torch.nn import functional as F

from object_frame import frame_objects


class ViewOccupancyResidual(nn.Module):
    """Estimate local corrections from each view before pooling its contribution."""

    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Conv3d(4, 8, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(8, 1, 1),
        )
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, joint, evidence, consensus, present):
        # Keep this branch on the same coarse lattice as the existing context.
        joint_context = F.avg_pool3d(joint, 2)
        consensus = F.avg_pool3d(consensus, 2)
        rows = torch.where(present)[0]
        view_context = F.avg_pool3d(evidence[present], 2)
        difference = view_context - joint_context[rows]
        inputs = torch.cat(
            (view_context, joint_context[rows], consensus[rows], difference), dim=1
        )
        correction = self.score(inputs).tanh() * difference
        by_view = correction.new_zeros((*present.shape, *correction.shape[1:]))
        by_view[present] = correction
        counts = present.sum(dim=1)[:, None, None, None, None]
        pooled = 4 * by_view.sum(dim=1) / counts
        return F.interpolate(
            pooled, size=joint.shape[-3:], mode="trilinear", align_corners=False
        )


class OccupancyFusion(nn.Module):
    def __init__(self, lattice_side=None, view_residual=False):
        super().__init__()
        if lattice_side is not None and lattice_side < 2:
            raise ValueError(
                "occupancy fusion lattice requires at least two sites per axis"
            )
        self.lattice_side = lattice_side
        self.context = nn.Sequential(
            nn.Conv3d(6, 12, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(12, 12, 3, padding=1),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv3d(18, 8, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(8, 1, 1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
        self.view_residual = ViewOccupancyResidual() if view_residual else None

    def forward(self, joint, singles, present, *, return_baseline=False):
        original = joint
        if self.lattice_side is not None and joint.shape[-1] != self.lattice_side:
            size = (self.lattice_side,) * 3
            joint = F.interpolate(
                joint, size=size, mode="trilinear", align_corners=True
            )
            singles = F.interpolate(
                singles.flatten(0, 1), size=size, mode="trilinear", align_corners=True
            ).unflatten(0, present.shape)
        valid = present[..., None, None, None, None]
        counts = valid.sum(dim=1)
        evidence = (singles / 4).tanh()
        mean = evidence.masked_fill(~valid, 0).sum(dim=1) / counts
        lower = evidence.masked_fill(~valid, torch.inf).amin(dim=1)
        upper = evidence.masked_fill(~valid, -torch.inf).amax(dim=1)
        agreement = ((singles > 0) & valid).sum(dim=1) / counts
        amount = ((counts - 1) / 7).expand_as(joint)
        joint_evidence = (joint / 4).tanh()
        inputs = torch.cat(
            (joint_evidence, mean, lower, upper, agreement, amount), dim=1
        )
        context = self.context(F.avg_pool3d(inputs, 2))
        features = F.interpolate(
            context, size=inputs.shape[-3:], mode="trilinear", align_corners=False
        )
        residual = self.refine(torch.cat((inputs, features), dim=1))
        correction = None
        if self.view_residual is not None:
            refined_evidence = ((joint + residual) / 4).tanh()
            correction = self.view_residual(refined_evidence, evidence, mean, present)
        if residual.shape[-3:] != original.shape[-3:]:
            residual = F.interpolate(
                residual, size=original.shape[-3:], mode="trilinear", align_corners=True
            )
            if correction is not None:
                correction = F.interpolate(
                    correction,
                    size=original.shape[-3:],
                    mode="trilinear",
                    align_corners=True,
                )
        multi = counts > 1
        baseline = torch.where(multi, original + residual, original)
        fused = (
            baseline
            if correction is None
            else torch.where(multi, baseline + correction, baseline)
        )
        return (fused, baseline) if return_baseline else fused


def occupancy_evidence_bounds(joint, singles, present):
    valid = present[..., None, None, None, None]
    lower = singles.masked_fill(~valid, torch.inf).amin(dim=1)
    upper = singles.masked_fill(~valid, -torch.inf).amax(dim=1)
    return torch.minimum(lower, joint), torch.maximum(upper, joint)


class BoundedEvidenceFusion(nn.Module):
    """Learn spatial corrections within the evidence provided by the views."""

    def __init__(self, lattice_side):
        super().__init__()
        if lattice_side is None or lattice_side < 2:
            raise ValueError(
                "bounded evidence fusion requires a lattice side of at least two"
            )
        self.lattice_side = lattice_side
        self.spatial = nn.Sequential(
            nn.Conv3d(6, 12, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(12, 12, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(12, 1, 1),
        )
        nn.init.zeros_(self.spatial[-1].weight)
        nn.init.zeros_(self.spatial[-1].bias)

    def forward(self, joint, singles, present, *, bounds=None):
        size = (self.lattice_side,) * 3

        def resize(volume, shape):
            return F.interpolate(
                volume, size=shape, mode="trilinear", align_corners=True
            )

        valid = present[..., None, None, None, None]
        count = valid.sum(dim=1).clamp_min(1)
        support = resize(singles.flatten(0, 1), size).unflatten(0, present.shape)
        support = (support / 4).tanh()
        features = torch.cat(
            (
                (resize(joint, size) / 4).tanh(),
                support.masked_fill(~valid, 0).sum(dim=1) / count,
                support.masked_fill(~valid, torch.inf).amin(dim=1),
                support.masked_fill(~valid, -torch.inf).amax(dim=1),
                ((support > 0) & valid).sum(dim=1) / count,
                ((count - 1) / 7).expand_as(support[:, 0]),
            ),
            dim=1,
        )
        correction = resize(self.spatial(features).tanh(), joint.shape[-3:])
        lower, upper = (
            occupancy_evidence_bounds(joint, singles, present)
            if bounds is None
            else bounds
        )
        fused = (joint + correction * (upper - lower)).clamp(min=lower, max=upper)
        return torch.where(count > 1, fused, joint)


def occupancy_fusion_from_checkpoint(state):
    if "occupancy_fusion" not in state:
        return None
    lattice = state.get("occupancy_fusion_lattice")
    if state.get("occupancy_fusion_bounded_evidence", False):
        fusion = BoundedEvidenceFusion(lattice)
    else:
        fusion = OccupancyFusion(
            lattice, state.get("occupancy_fusion_view_residual", False)
        )
    fusion.load_state_dict(state["occupancy_fusion"])
    return fusion


def decode_single_views(encoder, codec, images, present, center, scale, object_frame):
    if object_frame:
        images = frame_objects(images, present)
    valid = images[present][:, None]
    single = torch.ones((len(valid), 1), device=images.device, dtype=torch.bool)
    codes = encoder(valid, single)
    volumes = codec.decode(codes * scale + center)
    padded = volumes.new_zeros((*present.shape, *volumes.shape[1:]))
    padded[present] = volumes
    return padded
