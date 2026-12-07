"""Measure precision and coverage of multi-photo surface tracks with reference poses."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2Model

from object_frame import frame_objects
from pretrained_rgb_geometry import dino_patch_features
from probe_surface_correspondence import (
    epipolar_candidates,
    held_out_surfaces,
    triangulate_pairs,
)
from shiyan.three_d.data import file_digest, write_json
from shape_codec import image_encoder_from_checkpoint


METHODS = ("two_view", "cycle", "three_ray", "four_ray", "three_ray_refit")
PATCH_DISTANCE = 0.065
RAY_DISTANCE = 0.055
DEPTH_DISTANCE = 0.10
DEPTH_METHODS = ("depth_pair", "depth_three_ray")


def pair_candidates(features, origins, rays, visible):
    ranked, mutual = {}, {}
    for a, b in combinations(range(len(features)), 2):
        admitted = epipolar_candidates(rays[a], rays[b], origins[b] - origins[a])
        admitted &= visible[a, :, None] & visible[b, None, :]
        score = (features[a] @ features[b].T).masked_fill(~admitted, -torch.inf)
        for source, destination, matrix in ((a, b, score), (b, a, score.T)):
            top = matrix.topk(5, dim=-1)
            ranked[source, destination] = top.indices.masked_fill(
                ~torch.isfinite(top.values), -1
            )
        left = ranked[a, b][:, 0]
        right = ranked[b, a][:, 0]
        first = torch.arange(len(left), device=left.device)
        matched = (left >= 0) & (right[left.clamp_min(0)] == first)
        mutual[a, b] = first[matched], left[matched]
    return ranked, mutual


def support_for_pair(a, b, pa, pb, points, ranked, origins, rays):
    cycle = torch.zeros(len(points), dtype=torch.long, device=points.device)
    agrees = torch.zeros_like(cycle)
    eye = torch.eye(3, device=points.device, dtype=points.dtype)
    first, second = rays[a, pa], rays[b, pb]
    left = eye - first[..., None] * first[:, None, :]
    right = eye - second[..., None] * second[:, None, :]
    system = left + right
    target = left @ origins[a] + right @ origins[b]
    for c in range(len(rays)):
        if c in (a, b):
            continue
        first = ranked[a, c][pa]
        second = ranked[b, c][pb]
        top = first[:, 0]
        consistent = (top >= 0) & (top == second[:, 0])
        consistent &= ranked[c, a][top.clamp_min(0), 0] == pa
        consistent &= ranked[c, b][top.clamp_min(0), 0] == pb
        cycle += consistent

        compatible = (first >= 0) & (first[:, :, None] == second[:, None, :]).any(-1)
        ray = rays[c, first.clamp_min(0)]
        offset = points[:, None, :] - origins[c]
        depth = (ray * offset).sum(-1)
        miss = (offset - depth[..., None] * ray).norm(dim=-1)
        # Reject a third view that offers effectively the same forward ray as an anchor.
        angle_a = (ray * rays[a, pa, None]).sum(-1).abs()
        angle_b = (ray * rays[b, pb, None]).sum(-1).abs()
        support = compatible & (depth > 0) & (miss <= RAY_DISTANCE)
        support &= (angle_a < 0.99) & (angle_b < 0.99)
        found = support.any(-1)
        agrees += found
        nearest = miss.masked_fill(~support, torch.inf).argmin(dim=-1)
        chosen = ray[torch.arange(len(points), device=points.device), nearest]
        perpendicular = eye - chosen[..., None] * chosen[:, None, :]
        perpendicular = perpendicular * found[:, None, None]
        system += perpendicular
        target += perpendicular @ origins[c]
    refined = torch.linalg.solve_ex(system, target[..., None])[0].squeeze(-1)
    return cycle, agrees, refined


def patch_depth(encoder, images):
    images = images.unsqueeze(0)
    present = torch.ones(images.shape[:2], dtype=torch.bool, device=images.device)
    images, context = frame_objects(images, present, return_context=True)
    _, _, logits = encoder.encode_views(images, present, return_ray_intervals=True)
    coordinate = (torch.arange(16, device=images.device) + 0.5) / 8 - 1
    y, x = torch.meshgrid(coordinate, coordinate, indexing="ij")
    raw = torch.stack((x, y), dim=-1).flatten(0, 1)
    cropped = (raw - context[:, None, :2]) / context[:, None, 2:3].exp()
    grid = torch.where(context[:, None, 5:6] > 0.5, cropped, raw)
    observed = (grid.abs() <= 1).all(-1)
    sampled = F.grid_sample(
        logits[:, (0, 3)], grid.unsqueeze(2), align_corners=False
    ).squeeze(-1)
    return sampled[:, 0], observed & (sampled[:, 1] > 0)


def depth_supported(points, a, b, pa, pb, origins, evidence):
    near, observed, targets = evidence
    forward = F.normalize(targets - origins, dim=-1)
    first = (points - targets[a]) @ forward[a]
    second = (points - targets[b]) @ forward[b]
    return (
        observed[a, pa]
        & observed[b, pb]
        & ((first - near[a, pa]).abs() <= DEPTH_DISTANCE)
        & ((second - near[b, pb]).abs() <= DEPTH_DISTANCE)
    )


def assess_asset(features, origins, rays, targets, depth=None):
    visible = targets[..., 3] > 0.5
    ranked, mutual = pair_candidates(features, origins, rays, visible)
    methods = len(METHODS) + (len(DEPTH_METHODS) if depth is not None else 0)
    accepted = torch.zeros(methods, dtype=torch.long, device=features.device)
    accurate = torch.zeros_like(accepted)
    paired_observations = torch.zeros_like(accepted)
    coverage = torch.zeros(
        (methods, *visible.shape), dtype=torch.bool, device=features.device
    )
    for (a, b), (pa, pb) in mutual.items():
        points, usable = triangulate_pairs(
            origins[a], rays[a, pa], origins[b], rays[b, pb]
        )
        pa, pb, points = pa[usable], pb[usable], points[usable]
        cycle, agrees, refined = support_for_pair(
            a, b, pa, pb, points, ranked, origins, rays
        )
        take = (
            torch.ones_like(cycle, dtype=torch.bool),
            cycle >= 1,
            agrees >= 1,
            agrees >= 2,
            agrees >= 1,
        )
        fitted = (points, points, points, points, refined)
        if depth is not None:
            supported = depth_supported(points, a, b, pa, pb, origins, depth)
            take += (supported, supported & (agrees >= 1))
            fitted += (points, points)
        for method, (selected, position) in enumerate(zip(take, fitted, strict=True)):
            good_a = (position - targets[a, pa, :3]).norm(dim=-1) <= PATCH_DISTANCE
            good_b = (position - targets[b, pb, :3]).norm(dim=-1) <= PATCH_DISTANCE
            accepted[method] += selected.sum()
            both = selected & good_a & good_b
            accurate[method] += both.sum()
            paired_observations[method] += (selected & good_a).sum() + (
                selected & good_b
            ).sum()
            coverage[method, a, pa[both]] = True
            coverage[method, b, pb[both]] = True
    return torch.stack(
        (accepted, accurate, paired_observations, coverage.flatten(1).sum(1))
    ).cpu().T.tolist(), int(visible.sum())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "dino", "projection", "reference-cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--depth-geometry", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output path")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.18)
    checkpoint = torch.load(args.projection, map_location="cpu", weights_only=True)
    if checkpoint["dino_weights_sha256"] != file_digest(
        args.dino / "model.safetensors"
    ):
        raise ValueError("projection expects different DINO weights")
    dino = (
        Dinov2Model.from_pretrained(args.dino, local_files_only=True).to(device).eval()
    )
    projection = nn.Conv2d(384, 96, 1, bias=False).to(device).eval()
    projection.load_state_dict({"weight": checkpoint["weight"]})
    encoder = None
    names = METHODS
    if args.depth_geometry is not None:
        state = torch.load(args.depth_geometry, map_location="cpu", weights_only=True)
        if not (state.get("photo_ray_context") and state.get("object_frame")):
            parser.error("use a checkpoint with framed photo ray predictions")
        encoder = image_encoder_from_checkpoint(state).to(device).eval()
        encoder.load_state_dict(state["encoder"])
        names += DEPTH_METHODS
    rows = []
    for name, images, targets, _, (origins, rays, cameras) in held_out_surfaces(
        args.dataset, args.reference_cache, include_rays=True
    ):
        images = images.to(device)
        features = projection(dino_patch_features(dino, images))
        features = F.normalize(features.flatten(2).transpose(1, 2), dim=-1)
        targets = targets.flatten(2).transpose(1, 2).to(device)
        depth = None
        if encoder is not None:
            depth = (*patch_depth(encoder, images), cameras[:, 3:6].to(device))
        measures, visible = assess_asset(
            features, origins.to(device), rays.to(device), targets, depth
        )
        rows.append({"asset": name, "visible_patches": visible, "counts": measures})
        if len(rows) % 10 == 0:
            print(json.dumps({"held_out_assets": len(rows)}), flush=True)
    counts = np.array([row["counts"] for row in rows])
    visible = np.array([row["visible_patches"] for row in rows])
    totals = counts.sum(0)
    draws = np.random.default_rng(15431).integers(len(rows), size=(4000, len(rows)))
    samples = counts[draws].sum(1)
    precision = samples[..., 1] / samples[..., 0].clip(min=1)
    delta = np.quantile(precision - precision[:, :1], (0.025, 0.975), axis=0).T
    write_json(
        args.output,
        {
            "assets": len(rows),
            "pairs_per_asset": 28,
            "uses_reference_cameras_and_foreground": True,
            "surface_point_tolerance": PATCH_DISTANCE,
            "support_ray_tolerance": RAY_DISTANCE,
            "predicted_depth_tolerance": DEPTH_DISTANCE
            if encoder is not None
            else None,
            "depth_geometry_checkpoint": str(args.depth_geometry)
            if encoder is not None
            else None,
            "visible_patches": int(visible.sum()),
            "measures": [
                "accepted",
                "matches_both_surfaces",
                "directional_matches",
                "covered_patches",
            ],
            "summary": {
                name: {
                    "counts": total.tolist(),
                    "precision": float(total[1] / max(total[0], 1)),
                    "precision_delta_ci95": delta[i].tolist(),
                    "visible_patch_coverage": float(total[3] / visible.sum()),
                    "assets_with_ten_accurate_pairs": int(
                        (counts[:, i, 1] >= 10).sum()
                    ),
                }
                for i, (name, total) in enumerate(zip(names, totals, strict=True))
            },
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
