"""Separate ray-visible false positives from the errors pruning cannot fix."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from diagnose_silhouettes import camera_basis
from object_frame import frame_objects
from shape_codec import (
    codec_from_checkpoint,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import image_tensor, render_views
from shiyan.three_d import ASSET_RADIUS


def ray_observations(mesh, points, dimensions, camera):
    origin, forward, right, up = camera_basis(camera)
    directions = points - origin
    depth = directions @ forward
    width, height = dimensions
    pitch = 0.9 / min(width, height)
    in_view = (
        (depth > 0)
        & (np.abs(directions @ right) < depth * pitch * width / 2)
        & (np.abs(directions @ up) < depth * pitch * height / 2)
    )
    supported = np.flatnonzero(in_view)
    offset = np.full(len(points), np.nan, dtype=np.float32)
    if not len(supported):
        return in_view, in_view.copy(), offset
    rays = directions[supported]
    hits, matched, _ = mesh.ray.intersects_location(
        np.broadcast_to(origin, rays.shape), rays, multiple_hits=False
    )
    miss = in_view.copy()
    miss[supported[matched]] = False
    before = miss.copy()
    query_distance = np.linalg.norm(rays[matched], axis=-1)
    hit_distance = np.linalg.norm(hits - origin, axis=-1)
    before[supported[matched]] = query_distance < hit_distance - 0.004
    offset[supported[matched]] = hit_distance - query_distance
    return miss, before, offset


def observations(job):
    index, digest, source, settings = job
    asset = Asset(source)
    points = (
        np.random.default_rng(28104 + index)
        .uniform(-1, 1, (16384, 3))
        .astype(np.float32)
    )
    images, _, dimensions, cameras = render_views(
        asset, np.random.default_rng([38624, int(digest[:8], 16)]), *settings
    )
    order = np.random.default_rng(114).permutation(8)
    rays = [
        ray_observations(asset.solid, points, dimensions[i], cameras[i]) for i in order
    ]
    misses, before, offsets = (np.stack(values) for values in zip(*rays, strict=True))
    return images[order], points, asset.contains(points), misses, before, offsets


def occupancy_iou(estimate, truth):
    union = np.count_nonzero(estimate | truth)
    return float(np.count_nonzero(estimate & truth) / max(1, union))


def score_visibility(estimate, truth, misses, before):
    wrong = estimate & ~truth
    correct = estimate & truth
    return {
        "base_iou": occupancy_iou(estimate, truth),
        "silhouette_pruned_iou": occupancy_iou(estimate & ~misses, truth),
        "first_hit_pruned_iou": occupancy_iou(estimate & ~before, truth),
        "best_prune_only_iou": occupancy_iou(correct, truth),
        "false_positive_probes": int(wrong.sum()),
        "false_positive_probes_removed": int((wrong & before).sum()),
        "true_positive_probes_removed": int((correct & before).sum()),
    }


def score_depth_completion(estimate, truth, points, before, offsets):
    bounded = np.abs(points).max(axis=-1) <= ASSET_RADIUS + 0.05
    depth_hull = bounded & ~before & np.isfinite(offsets).any(axis=0)
    metrics = {"depth_hull_iou": occupancy_iou(depth_hull, truth)}
    for thickness in (0.01, 0.025, 0.05, 0.10):
        shell = depth_hull & ((offsets >= -thickness) & (offsets <= 0)).any(axis=0)
        complete = ((estimate & bounded) | shell) & ~before
        metrics[f"visible_shell_{thickness}_iou"] = occupancy_iou(shell, truth)
        metrics[f"depth_completed_{thickness}_iou"] = occupancy_iou(complete, truth)
        metrics[f"depth_completed_{thickness}_added_true"] = int(
            (shell & ~estimate & truth).sum()
        )
        metrics[f"depth_completed_{thickness}_added_false"] = int(
            (shell & ~estimate & ~truth).sum()
        )
    return metrics


def noisy_depth_metrics(estimate, truth, points, misses, offsets, noise, levels):
    metrics = {}
    observations = np.isfinite(offsets).sum(axis=0)
    required_votes = np.minimum(observations, np.maximum(2, (observations + 2) // 3))
    for sigma in levels:
        noisy = offsets + sigma * noise[:, None]
        confident = noisy > max(0.004, sigma)
        free_candidates = {
            "strict": (noisy > 0.004).any(axis=0),
            "buffered": confident.any(axis=0),
            "consensus": (observations > 0) & (confident.sum(axis=0) >= required_votes),
        }
        for label, free_space in free_candidates.items():
            before = misses | free_space
            result = score_depth_completion(estimate, truth, points, before, noisy)
            prefix = f"depth_offset_sigma_{sigma:g}_{label}"
            metrics[f"{prefix}_hull_iou"] = result["depth_hull_iou"]
            metrics[f"{prefix}_completed_iou"] = result["depth_completed_0.1_iou"]
    return metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--depth-noise-sigma", type=float, nargs="+", default=[])
    args = parser.parse_args()
    if any(not np.isfinite(level) or level <= 0 for level in args.depth_noise_sigma):
        parser.error("depth noise scales must be finite and positive")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        r["digest"]: Path(r["path"])
        for r in json.loads((args.dataset / "preparation.json").read_text())["sources"]
    }
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    jobs = [
        (i, r["digest"], sources[r["digest"]], settings)
        for i, r in enumerate(manifest["assets"])
        if r["split"] == "val"
    ]
    if not jobs or args.workers < 1 or args.output.exists():
        parser.error(
            "use a new output, a nonempty dev split, and positive worker count"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    codec = codec_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
    center, scale = center.to(device), scale.to(device)
    counts = (1, 2, 4, 8)
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for (index, _, source, _), (rgb, points, truth, misses, before, offsets) in zip(
            jobs, pool.map(observations, jobs), strict=True
        ):
            images = torch.stack([image_tensor(x) for x in rgb])[None].to(device)
            query = torch.from_numpy(points)[None].to(device)
            results = {}
            noise = np.random.default_rng([29181, index]).standard_normal(len(offsets))
            for count in counts:
                present = torch.ones(1, count, dtype=torch.bool, device=device)
                views = images[:, :count]
                if state.get("object_frame"):
                    views = frame_objects(views, present)
                volume = codec.decode(encoder(views, present) * scale + center)
                estimate = sample_volume_logits(volume, query)[0].cpu().numpy() > 0
                results[str(count)] = score_visibility(
                    estimate,
                    truth,
                    misses[:count].any(axis=0),
                    before[:count].any(axis=0),
                )
                results[str(count)].update(
                    score_depth_completion(
                        estimate,
                        truth,
                        points,
                        before[:count].any(axis=0),
                        offsets[:count],
                    )
                )
                if args.depth_noise_sigma:
                    results[str(count)].update(
                        noisy_depth_metrics(
                            estimate,
                            truth,
                            points,
                            misses[:count].any(axis=0),
                            offsets[:count],
                            noise[:count],
                            args.depth_noise_sigma,
                        )
                    )
            rows.append({"asset": source.stem, "scores": results})
            if len(rows) % 10 == 0 or len(rows) == len(jobs):
                print(
                    json.dumps({"evaluated": len(rows), "total": len(jobs)}), flush=True
                )
    summary = {}
    for count in counts:
        values = [row["scores"][str(count)] for row in rows]
        summary[str(count)] = {
            key: mean(row[key] for row in values)
            if key.endswith("iou")
            else sum(row[key] for row in values)
            for key in values[0]
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(
            {
                "checkpoint": str(args.checkpoint),
                "ground_truth_depth_and_cameras": True,
                "simulated_camera_depth_offset_sigmas": args.depth_noise_sigma,
                "summary": summary,
                "assets": rows,
            },
            stream,
            indent=2,
        )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
