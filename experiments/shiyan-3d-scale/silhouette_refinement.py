"""Measure where reliable RGB silhouettes contradict a reconstructed occupancy field."""

import math

import torch
from torch.nn import functional as F

from object_frame import uniform_background_foreground
from shiyan.three_d.camera import camera_origins, project_points_with_depth


def observed_masks(images, side=48):
    masks, reliable = uniform_background_foreground(images)
    maps = F.adaptive_avg_pool2d(masks[:, None].float(), side)[:, 0] >= 0.25
    return maps, reliable & (maps.sum(dim=(1, 2)) >= 12)


def camera_pool(device):
    yaw = torch.arange(16, device=device) * (2 * math.pi / 16)
    elevation = torch.tensor([-0.35, -0.05, 0.25, 0.55, 0.9], device=device)
    angles = torch.cartesian_prod(yaw, elevation)
    cameras = torch.zeros(len(angles), 8, device=device)
    cameras[:, 0] = angles[:, 0].cos()
    cameras[:, 1] = angles[:, 0].sin()
    cameras[:, 2] = angles[:, 1]
    return cameras


def project(points, cameras):
    return project_points_with_depth(points[None], cameras[None])[0][0]


def mask_coordinates(coords, side):
    pixels = ((coords + 1) * (side / 2)).floor().long()
    valid = ((pixels >= 0) & (pixels < side)).all(dim=-1)
    pixels = pixels.clamp(0, side - 1)
    index = pixels[..., 1] * side + pixels[..., 0]
    return index, valid


def silhouette_pose_scores(support, observed, cameras):
    side = observed.shape[0]
    lower, upper = torch.where(observed)
    target_bounds = torch.stack(
        (
            torch.stack((upper.min(), lower.min())),
            torch.stack((upper.max(), lower.max())),
        )
    )
    target_bounds = (target_bounds.float() + 0.5) * (2 / side) - 1
    projected = project(support, cameras)
    lo, hi = projected.amin(dim=1), projected.amax(dim=1)
    scale = (target_bounds.diff(dim=0) / (hi - lo).clamp_min(0.01)).amin(
        dim=1, keepdim=True
    )
    shift = target_bounds.mean(dim=0) - (hi + lo) * (scale / 2)
    indices, valid = mask_coordinates(projected * scale[:, None] + shift[:, None], side)
    masks = projected.new_zeros((len(cameras), side**2))
    masks.scatter_reduce_(1, indices, valid.to(masks.dtype), reduce="amax")
    masks = F.max_pool2d(masks.reshape(-1, 1, side, side), 3, stride=1, padding=1)[
        :, 0
    ].bool()
    score = (masks & observed).sum(dim=(1, 2)) / (masks | observed).sum(
        dim=(1, 2)
    ).clamp_min(1)
    return scale, shift, score


def fit_silhouette_poses(
    support, observed, cameras, direction_confidence=None, *, candidate_limit=4
):
    if candidate_limit < 1:
        raise ValueError("candidate_limit must be positive")
    if len(support) < 16 or not len(cameras):
        return cameras[:0], support[:0, :1], support[:0, :2], 0.0
    scale, shift, score = silhouette_pose_scores(support, observed, cameras)
    shortlist_size = min(candidate_limit, len(cameras))
    if direction_confidence is None:
        values, selected = score.topk(shortlist_size)
        keep = (values >= values[0] - 0.07) & (values >= 0.52)
        best = values[0]
    else:
        best = score.max()
        plausible = (score >= best - 0.12) & (score >= 0.52)
        ranked = (score + 0.13 * direction_confidence).masked_fill(
            ~plausible, -torch.inf
        )
        values, selected = ranked.topk(shortlist_size)
        keep = values.isfinite()
    selected = selected[keep]
    return cameras[selected], scale[selected], shift[selected], float(best)


def refine_silhouette_candidates(support, observed, seeds):
    """Refine each accepted orientation independently to retain distinct modes."""
    if not len(seeds):
        return seeds, support[:0, :1], support[:0, :2], seeds
    candidates = seeds
    neighborhoods = []
    for radius in (10.0, 5.0):
        offsets = candidates.new_tensor((0.0, -radius, radius)).deg2rad()
        offsets = torch.cartesian_prod(offsets, offsets)
        yaw = candidates[:, 1].atan2(candidates[:, 0])
        headings = yaw[:, None] + offsets[None, :, 0]
        elevation = (candidates[:, 2, None] + offsets[None, :, 1]).clamp(-1.2, 1.2)
        grid = candidates[:, None].expand(-1, len(offsets), -1).clone()
        grid[..., 0], grid[..., 1], grid[..., 2] = (
            headings.cos(),
            headings.sin(),
            elevation,
        )
        neighborhood = grid.flatten(0, 1)
        scale, shift, score = silhouette_pose_scores(support, observed, neighborhood)
        neighborhoods.append(neighborhood)
        maxima = score.reshape(len(seeds), -1).argmax(dim=-1)
        selected = torch.arange(len(seeds), device=seeds.device) * len(offsets) + maxima
        candidates = neighborhood[selected]
    order = score[selected].argsort(descending=True, stable=True)
    selected = selected[order]
    return (
        neighborhood[selected],
        scale[selected],
        shift[selected],
        torch.cat(neighborhoods),
    )


def directional_prior_confidence(candidates, directions, logits):
    rays = F.normalize(camera_origins(candidates), dim=-1)
    alignment = rays @ directions.T
    prior = (32 * (alignment - 1) + logits.log_softmax(dim=-1)).logsumexp(dim=-1)
    return (prior - prior.max()).exp()


def rank_local_pose_prior(
    support, observed, candidates, directions, logits, *, return_cost=False
):
    """Score local orientations with RGB pose probabilities and silhouette agreement."""
    scale, shift, overlap = silhouette_pose_scores(support, observed, candidates)
    rays = F.normalize(camera_origins(candidates), dim=-1)
    confidence = directional_prior_confidence(candidates, directions, logits)
    plausible = (overlap >= overlap.max() - 0.12) & (overlap >= 0.52)
    score = (overlap + 0.13 * confidence).masked_fill(~plausible, -torch.inf)
    original_score = score
    selected = []
    for _ in range(4):
        index = score.argmax()
        if not score[index].isfinite():
            break
        selected.append(index)
        nearby = (rays @ rays[index]) >= math.cos(math.radians(10))
        score = score.masked_fill(nearby, -torch.inf)
    if not selected:
        selected = [overlap.argmax()]
        original_score = overlap
    indices = torch.stack(selected)
    result = (candidates[indices], scale[indices], shift[indices])
    if return_cost:
        costs = original_score[indices]
        return (*result, costs[0] - costs)
    return result


def exclusion(points, cameras, scale, shift, observed):
    if not len(cameras):
        return torch.zeros(len(points), dtype=torch.bool, device=points.device)
    side = observed.shape[0]
    allowed = (
        F.max_pool2d(observed[None, None].float(), 5, stride=1, padding=2)
        .flatten()
        .bool()
    )
    indices, visible = mask_coordinates(
        project(points, cameras) * scale[:, None] + shift[:, None], side
    )
    return (visible & ~allowed[indices]).all(dim=0)
