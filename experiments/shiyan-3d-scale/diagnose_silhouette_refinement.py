"""Compare observed-silhouette carving on held-out RGB inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from evaluate import occupancy_iou, reference
from object_frame import frame_objects
from shape_codec import (
    codec_from_checkpoint,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from shiyan.three_d.camera import camera_targets
from shiyan.three_d.data import image_tensor, write_json
from silhouette_refinement import (
    camera_pool,
    exclusion,
    fit_silhouette_poses,
    observed_masks,
)


def rates(logits, truth, estimated_votes, known_votes):
    variants = {
        "base": logits > 0,
        "inferred_prune": (logits > 0) & (estimated_votes < 2),
        "reference_prune": (logits > 0) & (known_votes < 2),
        "inferred_support": (logits > -0.25) & (estimated_votes < 1),
        "reference_support": (logits > -0.25) & (known_votes < 1),
    }
    return {
        name: occupancy_iou(prediction.cpu().numpy(), truth)
        for name, prediction in variants.items()
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    entries = [
        (index, row)
        for index, row in enumerate(manifest["assets"])
        if row["split"] == "val"
    ]
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    jobs = [
        (
            sources[row["digest"]],
            28104 + index,
            [38624, int(row["digest"][:8], 16)],
            settings,
        )
        for index, row in entries
    ]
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
    axis = torch.linspace(-0.85, 0.85, 32, device=device)
    pool = torch.cartesian_prod(axis, axis, axis)
    cameras = camera_pool(device)
    order = np.random.default_rng(114).permutation(8)
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        for (_, entry), (points, inside, length, _, _, rendered) in zip(
            entries, executor.map(reference, jobs), strict=True
        ):
            photos, _, sizes, cameras_gt = rendered
            images = torch.stack([image_tensor(photos[k]) for k in order]).to(device)
            masks, reliable = observed_masks(images)
            known = camera_targets(
                torch.as_tensor(cameras_gt[order], dtype=torch.float32, device=device),
                torch.as_tensor(sizes[order], dtype=torch.float32, device=device),
            )
            queries = torch.from_numpy(points[:length]).to(device)
            results = []
            for count in (1, 2, 4, 8):
                present = torch.ones((1, count), dtype=torch.bool, device=device)
                rgb = images[None, :count]
                if state.get("object_frame", False):
                    rgb = frame_objects(rgb, present)
                field = codec.decode(encoder(rgb, present) * scale + center)
                logits = sample_volume_logits(field, queries[None])[0]
                support = pool[sample_volume_logits(field, pool[None])[0] > 0]
                inferred_votes = torch.zeros(
                    len(queries), dtype=torch.int32, device=device
                )
                known_votes = torch.zeros_like(inferred_votes)
                pose_scores = []
                for view in torch.where(reliable[:count])[0].tolist():
                    observed = masks[view]
                    estimated, resize, shift, pose_score = fit_silhouette_poses(
                        support, observed, cameras
                    )
                    pose_scores.append(pose_score)
                    inferred_votes += exclusion(
                        queries, estimated, resize, shift, observed
                    )
                    known_votes += exclusion(
                        queries,
                        known[view : view + 1],
                        known.new_ones(1, 1),
                        known.new_zeros(1, 2),
                        observed,
                    )
                results.append(
                    {
                        "views": count,
                        "reliable_views": len(pose_scores),
                        "mean_pose_silhouette_iou": mean(pose_scores)
                        if pose_scores
                        else None,
                        **rates(logits, inside[:length], inferred_votes, known_votes),
                    }
                )
            rows.append({"asset": sources[entry["digest"]].stem, "results": results})
            if len(rows) % 10 == 0:
                print(
                    json.dumps({"measured": len(rows), "total": len(entries)}),
                    flush=True,
                )
    summary = {}
    for index, count in enumerate((1, 2, 4, 8)):
        values = [r["results"][index] for r in rows]
        summary[count] = {
            key: mean(row[key] for row in values if row[key] is not None)
            for key in values[0]
            if key != "views" and any(row[key] is not None for row in values)
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"summary": summary, "assets": rows})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
