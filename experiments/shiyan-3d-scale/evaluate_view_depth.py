"""Measure an RGB depth model on held-out views with exact render cameras."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from evaluate import occupancy_iou, reference
from prepare_depth import depth_view
from shiyan.three_d import ASSET_RADIUS
from shiyan.three_d.assets import Asset
from shiyan.three_d.camera import camera_targets, project_points_with_depth
from shiyan.three_d.data import file_digest, image_tensor, write_json
from train_view_depth import ViewDepth, depth_statistics, summarize_depth_statistics


TOLERANCES = (0.025, 0.05, 0.1, 0.2)


def reference_with_depth(job):
    result = reference(job)
    _, _, dimensions, poses = result[-1]
    asset = Asset(job[0])
    scale = job[-1][0] // 4
    depth = np.stack(
        [
            depth_view(asset, size, pose, scale)
            for size, pose in zip(dimensions, poses, strict=True)
        ]
    )
    return result, depth


def depth_hull_scores(mask, first_depth, cameras, dimensions, probes, truth):
    coordinates, query_depth = project_points_with_depth(probes[None], cameras[None])
    grid = coordinates[0, :, :, None]
    viewport = dimensions / dimensions.amax(dim=1, keepdim=True)
    in_frame = (coordinates[0].abs() <= viewport[:, None]).all(dim=-1) & (
        query_depth[0] > 0
    )
    support = (mask > 0).to(first_depth.dtype)
    rendered = F.grid_sample(
        torch.stack((support, first_depth * support), dim=1),
        grid,
        align_corners=False,
    )[..., 0]
    coverage, weighted_depth = rendered.unbind(dim=1)
    silhouette = coverage >= 0.5
    predicted_depth = weighted_depth / coverage.clamp_min(1e-6)
    allowed = probes.abs().amax(dim=-1) <= ASSET_RADIUS + 1e-6
    rows = []
    for count in range(1, len(mask) + 1):
        outside = in_frame[:count] & ~silhouette[:count]
        silhouette_hull = allowed & ~outside.any(dim=0)
        scores = {"silhouette_iou": occupancy_iou(silhouette_hull.cpu().numpy(), truth)}
        for tolerance in TOLERANCES:
            before_surface = (
                in_frame[:count]
                & silhouette[:count]
                & (query_depth[0, :count] < predicted_depth[:count] - tolerance)
            )
            hull = silhouette_hull & ~before_surface.any(dim=0)
            scores[f"depth_hull_iou_margin_{tolerance}"] = occupancy_iou(
                hull.cpu().numpy(), truth
            )
            if count >= 4:
                consensus = silhouette_hull & (before_surface.sum(dim=0) <= 1)
                scores[f"depth_consensus_iou_margin_{tolerance}"] = occupancy_iou(
                    consensus.cpu().numpy(), truth
                )
        rows.append({"views": count, **scores})
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error("use a positive worker count and a new output path")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entry_sources = {
        entry["digest"]: Path(entry["path"])
        for entry in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    jobs = [
        (
            entry_sources[row["digest"]],
            28104 + index,
            [38624, int(row["digest"][:8], 16)],
            settings,
        )
        for index, row in enumerate(manifest["assets"])
        if row["split"] == "val"
    ]
    if not jobs:
        parser.error("the dataset must contain dev assets")
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if source["manifest_sha256"] != file_digest(manifest_path):
        parser.error("the depth checkpoint must match the evaluated dataset")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViewDepth().to(device).eval()
    model.load_state_dict(source["model"])
    order = np.random.default_rng(114).permutation(8)
    rows = []
    totals = torch.zeros(7, device=device)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for job, (ref, truth_depth) in zip(
            jobs, pool.map(reference_with_depth, jobs), strict=True
        ):
            points, inside, count, _, _, rendered = ref
            images, _, dimensions, poses = rendered
            dimensions = torch.as_tensor(dimensions[order], device=device)
            cameras = camera_targets(
                torch.tensor(poses[order], dtype=torch.float32, device=device),
                dimensions,
            )
            photos = torch.stack([image_tensor(images[index]) for index in order]).to(
                device
            )
            probes = torch.from_numpy(points[:count]).to(device)
            mask, first_depth = model(photos)
            depth_target = torch.as_tensor(
                truth_depth[order], dtype=torch.float32, device=device
            )
            totals += depth_statistics(mask, first_depth, depth_target)
            results = depth_hull_scores(
                mask, first_depth, cameras, dimensions, probes, inside[:count]
            )
            reference_results = depth_hull_scores(
                (depth_target > 0).float() * 2 - 1,
                depth_target,
                cameras,
                dimensions,
                probes,
                inside[:count],
            )
            for estimated, expected in zip(results, reference_results, strict=True):
                estimated.update(
                    (f"reference_raster_{key}", value)
                    for key, value in expected.items()
                    if key != "views"
                )
            rows.append(
                {
                    "asset": job[0].stem,
                    "results": results,
                }
            )
    summary = {}
    for index in range(len(order)):
        values = [row["results"][index] for row in rows]
        target = 0.7 if index == 0 else 0.9
        summary[str(index + 1)] = {
            key: {
                "mean_iou": mean(value[key] for value in values),
                "meeting_target": sum(value[key] >= target for value in values),
            }
            for key in values[0]
            if key != "views"
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "checkpoint_sha256": file_digest(args.checkpoint),
            "source_epoch": source["epoch"],
            "reference_cameras": True,
            "held_out_views": True,
            "assets": len(rows),
            "pixel_depth": summarize_depth_statistics(totals),
            "summary": summary,
            "rows": rows,
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
