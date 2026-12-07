"""Measure 3D geometry carried by predicted rays when given reference cameras."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

import evaluate
from diagnose_silhouettes import camera_basis
from diagnose_view_spread import cached_assets
from object_frame import frame_objects
from shape_codec import image_encoder_from_checkpoint
from shiyan.three_d import ASSET_RADIUS
from shiyan.three_d.data import image_tensor, write_json


def raw_projection(points, dimensions, pose, image_size):
    origin, forward, right, up = camera_basis(pose)
    viewport = np.maximum(1, np.rint(dimensions * image_size / np.max(dimensions)))
    width, height = viewport
    rays = points - origin
    frontal_depth = rays @ forward
    divisor = np.maximum(frontal_depth, 1e-6) * (0.9 / min(viewport))
    xy = np.stack((rays @ right, -(rays @ up)), axis=-1) / divisor[:, None]
    local = xy + viewport / 2
    in_view = (
        (frontal_depth > 0)
        & (np.round(local, 12) >= 0).all(axis=1)
        & (np.round(local, 12) < viewport).all(axis=1)
    )
    padded = local + (image_size - viewport) // 2
    grid = 2 * padded / image_size - 1
    relative_depth = (points - pose[3:6]) @ forward
    return grid, relative_depth, in_view


def apply_crop(grid, context, in_view):
    use_crop = context[:, 5, None, None] > 0.5
    scale = context[:, 2, None, None].exp()
    offset = context[:, None, :2]
    observed = torch.where(use_crop, (grid - offset) / scale, grid)
    limit = 1 + 4 * torch.finfo(grid.dtype).eps
    return observed, in_view & (observed.abs() <= limit).all(dim=-1)


def projected_support(encoder, images, grids, depths, in_view):
    present = torch.ones(images.shape[:2], dtype=torch.bool, device=images.device)
    images, context = frame_objects(images, present, return_context=True)
    _, _, logits = encoder.encode_views(images, present, return_ray_intervals=True)
    near, span, _, foreground = logits.unbind(1)
    far = near + F.softplus(span)
    signal = torch.stack((near, far, foreground), dim=1)
    projected, observed = apply_crop(grids, context, in_view)
    sampled = F.grid_sample(
        signal, projected.unsqueeze(2), align_corners=False, padding_mode="border"
    ).squeeze(-1)
    near, far, foreground = sampled.unbind(1)
    hard = (foreground > 0) & (depths >= near - 0.004) & (depths <= far + 0.004)
    soft = foreground.sigmoid() * torch.sigmoid(
        torch.minimum(depths - near, far - depths) / 0.04
    )
    return observed, hard, soft


def score_prefixes(observed, hard, soft, truth, bounds):
    results = {}
    for count in (1, 2, 8):
        seen = observed[:count]
        count_seen = seen.sum(dim=0)
        vote = (hard[:count] & seen).sum(dim=0)
        confidence = (soft[:count] * seen).sum(dim=0) / count_seen.clamp_min(1)
        valid = (count_seen > 0) & bounds
        occupied = {
            "intersection": (vote == count_seen) & valid,
            "three_quarters": (4 * vote >= 3 * count_seen) & valid,
            "soft_mean": (confidence > 0.5) & valid,
        }
        scores = {}
        for method, predicted in occupied.items():
            intersection = int((predicted & truth).sum())
            union = int((predicted | truth).sum())
            scores[method] = intersection / union
        results[str(count)] = scores
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("dataset", "reference-cache", "checkpoint", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new report path")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.13)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not (state.get("photo_ray_context") and state.get("object_frame")):
        parser.error("use a checkpoint with framed photo ray predictions")
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    size = json.loads((args.dataset / "manifest.json").read_text())["image_size"]
    jobs = list(cached_assets(args.dataset, "val", args.reference_cache))
    if len(jobs) != 50 or not all(path.is_file() for _, path in jobs):
        parser.error("all 50 held-out reference packs must exist")
    order = np.random.default_rng(114).permutation(8)
    rows = []
    for name, cache in jobs:
        points, truth, count, _, _, (rgb, _, dimensions, cameras) = (
            evaluate.read_reference(cache)
        )
        xyz, truth = points[:count], torch.as_tensor(truth[:count], device=device)
        bounds = torch.as_tensor(
            np.abs(xyz).max(axis=1) <= ASSET_RADIUS + 0.05, device=device
        )
        transforms = [
            raw_projection(xyz, dimensions[i], cameras[i], size) for i in order
        ]
        grid_values, depth_values, visibility = zip(*transforms, strict=True)
        grids, depths = [
            torch.tensor(np.stack(v), dtype=torch.float32, device=device)
            for v in (grid_values, depth_values)
        ]
        in_view = torch.as_tensor(np.stack(visibility), device=device)
        images = torch.stack([image_tensor(rgb[i]) for i in order])[None].to(device)
        support = projected_support(encoder, images, grids, depths, in_view)
        rows.append({"asset": name, "scores": score_prefixes(*support, truth, bounds)})
        if len(rows) % 10 == 0:
            print(json.dumps({"processed": len(rows)}), flush=True)
    summary = {
        count: {
            method: mean(row["scores"][count][method] for row in rows)
            for method in values
        }
        for count, values in rows[0]["scores"].items()
    }
    write_json(
        args.output,
        {
            "assets": len(rows),
            "summary": summary,
            "uses_reference_cameras": True,
            "uses_reference_depth": False,
            "rows": rows,
            "checkpoint": str(args.checkpoint),
        },
    )


if __name__ == "__main__":
    main()
