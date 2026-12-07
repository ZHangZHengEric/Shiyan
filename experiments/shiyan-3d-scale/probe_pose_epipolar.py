"""Rank image-derived pose candidates jointly using cross-photo patch matches."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F

from audit_visible_free_space import pose_angles, score_free
from audit_exported_geometry import lattice_occupancy, probe_score
from diagnose_view_spread import cached_assets
from evaluate import read_reference
from native_codec import decode_geometry
from pretrained_rgb_geometry import dino_patch_features
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from shiyan.three_d.camera import camera_frame, camera_targets
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint
from silhouette_refinement import (
    camera_pool,
    exclusion,
    fit_silhouette_poses,
    observed_masks,
    rank_local_pose_prior,
    refine_silhouette_candidates,
)
from train_projection_pose import ProjectionPose


def patch_matches(descriptors, visible):
    pairs = {}
    for i, j in combinations(range(len(descriptors)), 2):
        left, right = visible[i].nonzero().flatten(), visible[j].nonzero().flatten()
        if min(len(left), len(right)) < 8:
            continue
        affinity = descriptors[i, left] @ descriptors[j, right].T
        scores, nearest = affinity.topk(2, dim=-1)
        back = affinity.argmax(dim=0)
        distinct = scores[:, 0] - scores[:, 1]
        good = (back[nearest[:, 0]] == torch.arange(len(left), device=left.device)) & (
            distinct >= 0.025
        )
        if good.sum() < 5:
            continue
        chosen = good.nonzero().flatten()
        chosen = chosen[distinct[chosen].argsort(descending=True)[:24]]
        right_index = right[nearest[chosen, 0]]
        weights = distinct[chosen].clamp(max=0.3)
        pairs[i, j] = (left[chosen], right_index, weights / weights.sum())
    return pairs


def pixel_rays(pose, scale, shift, coordinates):
    origin, forward, right, up = camera_frame(pose)
    canonical = (coordinates[None] - shift[:, None]) / scale[:, None]
    step = 0.45 / (1 + pose[:, 7]).clamp(0.25, 1)
    x, y = (canonical * step[:, None, None]).unbind(-1)
    rays = forward[:, None] + x[..., None] * right[:, None] - y[..., None] * up[:, None]
    return origin, F.normalize(rays, dim=-1)


def epipolar_agreement(left, right, weight):
    a, va = left
    b, vb = right
    baseline = b[None] - a[:, None]
    length = baseline.norm(dim=-1)
    baseline_unit = F.normalize(baseline, dim=-1)[:, :, None]
    normal_a = torch.linalg.cross(baseline_unit, va[:, None], dim=-1)
    normal_b = torch.linalg.cross(baseline_unit, vb[None], dim=-1)
    error_a = (F.normalize(normal_a, dim=-1) * vb[None]).sum(-1).abs()
    error_b = (F.normalize(normal_b, dim=-1) * va[:, None]).sum(-1).abs()
    reliable = (normal_a.norm(dim=-1) > 0.1) & (normal_b.norm(dim=-1) > 0.1)
    # Even an exact plane intersection only votes when it is away from an epipole.
    match = (-0.5 * ((error_a.square() + error_b.square()) / 0.03**2)).exp()
    score = (match * reliable * weight).sum(dim=-1)
    return score * (length >= 0.35)


def surface_agreement(left, right, weight, volume):
    a, va = left
    b, vb = right
    delta = (b[None] - a[:, None])[:, :, None]
    u, v = va[:, None], vb[None]
    cosine = (u * v).sum(-1)
    separation = 1 - cosine.square()
    left_offset = (delta * u).sum(-1)
    right_offset = (delta * v).sum(-1)
    t = (left_offset - cosine * right_offset) / separation.clamp_min(1e-6)
    s = (cosine * left_offset - right_offset) / separation.clamp_min(1e-6)
    first = a[:, None, None] + t[..., None] * u
    second = b[None, :, None] + s[..., None] * v
    midpoint = (first + second) * 0.5
    usable = (separation > 0.03) & (t > 0) & (s > 0) & (midpoint.abs().amax(-1) <= 1)
    field = sample_volume_logits(volume, midpoint.reshape(1, -1, 3)).reshape_as(t)
    gap = (first - second).norm(dim=-1)
    agreement = (-0.5 * (gap / 0.09).square() - field.abs() * 0.25).exp()
    return (agreement * usable * weight).sum(dim=-1)


def joint_choice(costs, pair_scores):
    if len(costs) == 1:
        return costs[0].argmin().reshape(1)
    options = torch.cartesian_prod(
        *(torch.arange(len(cost), device=cost.device) for cost in costs)
    )
    unary = torch.stack(
        [cost[choice] for cost, choice in zip(costs, options.T, strict=True)]
    ).mean(0)
    if not pair_scores:
        return options[unary.argmin()]
    agreement = torch.stack(
        [score[options[:, i], options[:, j]] for (i, j), score in pair_scores.items()]
    ).mean(0)
    return options[(unary - 0.12 * agreement).argmin()]


@torch.inference_mode()
def assess_asset(
    batch,
    encoder,
    codec,
    mesh,
    prior,
    dino,
    projection,
    normalization,
    state,
    device,
    use_surface,
):
    asset, cache = batch
    xyz, truth, count, _, _, (photos, _, dimensions, cameras) = read_reference(cache)
    order = np.random.default_rng(114).permutation(8)
    images = torch.stack([image_tensor(photo) for photo in photos[order]]).to(device)
    reference = camera_targets(
        torch.as_tensor(cameras[order], device=device),
        torch.as_tensor(dimensions[order], device=device),
    )
    points = torch.as_tensor(xyz[:count], device=device)[None]
    truth = truth[:count]
    code = encode_view_prefixes(encoder, images[None], (8,), state["object_frame"])[8]
    center, scale = normalization
    volume, detail = decode_geometry(codec, code * scale + center)
    bounds = (
        mesh.mesh_bounds(volume) if state.get("mesh_compact_bounds", False) else None
    )
    lattice = mesh.refined_lattice(volume, 256, bounds=bounds, detail=detail)
    if bounds is not None:
        lattice = (*lattice, bounds)
    predicted = lattice_occupancy(lattice, points)
    axis = torch.linspace(-1, 1, 22, device=device)
    support = torch.cartesian_prod(axis, axis, axis)
    support = support[sample_volume_logits(volume, support[None])[0] > 0]
    masks, enabled = observed_masks(images, 64)
    small_masks, _ = observed_masks(images, 16)
    features = projection(dino_patch_features(dino, images))
    descriptors = F.normalize(features.flatten(2).transpose(1, 2), dim=-1)
    angular_prior = prior(images)
    rough = camera_pool(device)
    options, accepted, costs = [], [], []
    for i in enabled.nonzero().flatten().tolist():
        seed, _, _, _ = fit_silhouette_poses(support, masks[i], rough)
        if len(seed):
            _, _, _, neighborhood = refine_silhouette_candidates(
                support, masks[i], seed
            )
            *poses, unary = rank_local_pose_prior(
                support,
                masks[i],
                neighborhood,
                prior.directions,
                angular_prior[i],
                return_cost=True,
            )
            options.append(poses)
            costs.append(unary)
            accepted.append(i)
    matches = patch_matches(descriptors[accepted], small_masks[accepted].flatten(1))
    axis = (torch.arange(16, device=device) + 0.5) * (2 / 16) - 1
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    centers = torch.stack((x, y), dim=-1).reshape(-1, 2)
    pairs, surface = {}, {}
    for (i, j), (a, b, weight) in matches.items():
        left, right = (
            pixel_rays(*options[i], centers[a]),
            pixel_rays(*options[j], centers[b]),
        )
        pair = epipolar_agreement(left, right, weight)
        pairs[i, j] = pair
        if use_surface:
            surface[i, j] = 0.5 * (
                pair + surface_agreement(left, right, weight, volume)
            )
    choice = joint_choice(costs, pairs).tolist() if options else []
    profiles = {"prior": [0] * len(options), "joint": choice}
    if use_surface:
        profiles["surface"] = joint_choice(costs, surface).tolist() if options else []
    output = {
        "asset": asset,
        "matches": sum(len(x[0]) for x in matches.values()),
        "pairs": len(matches),
    }
    output["angles"] = [
        {
            "photo": i,
            "oracle": float(angles.min()),
            **{name: float(angles[chosen[k]]) for name, chosen in profiles.items()},
        }
        for k, (i, poses) in enumerate(zip(accepted, options, strict=True))
        for angles in (pose_angles(poses[0], reference[i : i + 1]),)
    ]
    output["occupancy"] = {"base": probe_score(predicted, truth)}
    for profile, chosen in profiles.items():
        votes = torch.zeros(len(predicted), dtype=torch.long, device=device)
        for i, pose, a in zip(accepted, options, chosen, strict=True):
            selected = [v[a : a + 1] for v in pose]
            votes += exclusion(points[0], *selected, masks[i])
        output["occupancy"][profile] = score_free(
            predicted, truth, votes.cpu().numpy() >= 2
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "dataset",
        "cache",
        "geometry",
        "projection",
        "pose-prior",
        "dino",
        "output",
    ):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--surface-agreement", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.17)
    state = torch.load(args.geometry, map_location="cpu", weights_only=True)
    encoder = image_encoder_from_checkpoint(state).eval().to(device)
    encoder.load_state_dict(state["encoder"])
    codec = codec_from_checkpoint(state).eval().to(device)
    codec.load_state_dict(state["codec"])
    mesh = mesh_head_from_checkpoint(state).eval().to(device)
    prior = ProjectionPose().eval().to(device)
    prior.load_state_dict(
        torch.load(args.pose_prior, map_location="cpu", weights_only=True)["model"]
    )
    from transformers import Dinov2Model

    match_state = torch.load(args.projection, map_location="cpu", weights_only=True)
    if match_state["dino_weights_sha256"] != file_digest(
        args.dino / "model.safetensors"
    ):
        parser.error("the match projection requires its original DINO weights")
    dino = (
        Dinov2Model.from_pretrained(args.dino, local_files_only=True).eval().to(device)
    )
    projection = torch.nn.Conv2d(384, 96, 1, bias=False).eval().to(device)
    projection.load_state_dict({"weight": match_state["weight"]})
    normalization = [x.to(device) for x in state["normalization"]]
    rows = []
    for batch in list(cached_assets(args.dataset, "val", args.cache))[: args.limit]:
        rows.append(
            assess_asset(
                batch,
                encoder,
                codec,
                mesh,
                prior,
                dino,
                projection,
                normalization,
                state,
                device,
                args.surface_agreement,
            )
        )
        print(json.dumps({"scored": len(rows)}), flush=True)
    angles = [photo for row in rows for photo in row["angles"]]
    profiles = (
        ("prior", "joint", "surface") if args.surface_agreement else ("prior", "joint")
    )
    summary = {
        method: {
            "mean_angle_degrees": mean(x[method] for x in angles),
            "within_10_degrees": sum(x[method] <= 10 for x in angles),
        }
        for method in (*profiles, "oracle")
    }
    for method in ("base", *profiles):
        summary.setdefault(method, {})["iou"] = mean(
            row["occupancy"][method]["iou"] for row in rows
        )
    write_json(
        args.output,
        {
            "assets": len(rows),
            "accepted_photos": len(angles),
            "summary": summary,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
