"""Compare photo-pair reconstruction across measured three-dimensional camera angles."""

import argparse
from inspect import getfile
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import __version__ as pillow_version

import evaluate
from native_codec import decode_geometry
from object_frame import frame_objects
from shape_codec import (
    ImageShapeEncoder,
    codec_from_checkpoint,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from shiyan.three_d.data import file_digest, image_tensor, write_json


def cached_assets(dataset, split, folder):
    manifest = json.loads((dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((dataset / "preparation.json").read_text())["sources"]
    }
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    implementation = (
        evaluate.CONTAINMENT_METHOD,
        np.__version__,
        trimesh.__version__,
        pillow_version,
        file_digest(Path(evaluate.__file__)),
        file_digest(Path(getfile(evaluate.Asset))),
        file_digest(Path(getfile(evaluate.render_views))),
    )
    for index, row in enumerate(manifest["assets"]):
        if row["split"] != split:
            continue
        digest = row["digest"]
        source = sources[digest]
        job = (source, 28104 + index, [38624, int(digest[:8], 16)], settings, {})
        cache = evaluate.reference_cache_path(folder, job, digest, implementation)
        yield source.stem, cache


def geometry_modules(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    codec = codec_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    codec.load_state_dict(state["codec"])
    if not isinstance(encoder, ImageShapeEncoder) or encoder.ray_fusion is not None:
        raise ValueError("this diagnostic requires a pooled encoder without ray fusion")
    if state.get("occupancy_fusion") is not None:
        raise ValueError("this diagnostic evaluates the direct occupancy field")
    center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
    return (
        encoder,
        codec,
        center.to(device),
        scale.to(device),
        state.get("object_frame"),
    )


def group_logits(modules, images, groups, probes):
    encoder, codec, center, scale, framed = modules
    device = images.device
    present = torch.ones(images.shape[:2], device=device, dtype=torch.bool)
    if framed:
        images = frame_objects(images, present)
    features, codes = encoder.encode_views(images, present)
    scores = []
    for start in range(0, len(groups), 2):
        batch = groups[start : start + 2]
        indices = torch.as_tensor(batch, device=device)
        latent = encoder.fuse_views(
            features[indices].flatten(0, 1),
            codes[indices].flatten(0, 1),
            torch.ones_like(indices, dtype=torch.bool),
        )
        field, _ = decode_geometry(codec, latent * scale + center)
        scores.append(
            sample_volume_logits(field, probes[None].expand(len(batch), -1, -1))
        )
    return torch.cat(scores)


def score_groups(modules, images, groups, probes, truth):
    predicted = group_logits(modules, images, groups, probes) > 0
    intersection = (predicted & truth).sum(dim=1)
    union = (predicted | truth).sum(dim=1)
    return (intersection / union.clamp_min(1)).cpu().numpy().astype(np.float64)


def angles_for_pairs(cameras, pairs):
    azimuth, elevation = cameras[:, :2].T
    cos_elevation = np.cos(elevation)
    directions = np.column_stack(
        (
            np.cos(azimuth) * cos_elevation,
            np.sin(azimuth) * cos_elevation,
            np.sin(elevation),
        )
    )
    first, second = np.asarray(pairs).T
    cosine = (directions[first] * directions[second]).sum(axis=1)
    return np.degrees(np.arccos(cosine.clip(-1, 1)))


def summarize(rows):
    scores = np.array([row["paired_iou"] for row in rows])
    bins = np.digitize([row["angles_degrees"] for row in rows], (60, 120))
    singles = np.array([row["single_iou"] for row in rows])
    first, second = np.asarray(list(combinations(range(8), 2))).T
    best_single = np.maximum(singles[:, :, first], singles[:, :, second])
    report = {}
    for index, label in enumerate(("under_60", "60_to_120", "120_or_more")):
        valid = bins == index
        counts = valid.sum(axis=1)
        included = counts > 0
        if not included.any():
            continue
        by_asset = (scores * valid[:, None]).sum(axis=2)[included] / counts[
            included, None
        ]
        delta = np.diff(by_asset, axis=1)[:, 0]
        rng = np.random.default_rng(129)
        draws = rng.choice(delta, (4000, len(delta)), replace=True).mean(axis=1)
        report[label] = {
            "assets": int(included.sum()),
            "pairs": int(valid.sum()),
            "asset_mean_iou": by_asset.mean(axis=0).tolist(),
            "paired_delta_95pct": np.quantile(draws, (0.025, 0.975)).tolist(),
            "joint_below_best_single": ((scores < best_single) & valid[:, None])
            .sum(axis=(0, 2))
            .tolist(),
        }
    return report


def summarize_counts(rows, field, threshold):
    scores = np.array([row[field] for row in rows])
    changes = np.diff(scores.mean(axis=2), axis=1)[:, 0]
    rng = np.random.default_rng(129)
    draws = rng.choice(changes, (4000, len(changes)), replace=True).mean(axis=1)
    return {
        "photo_sets_per_asset": scores.shape[2],
        "asset_mean_iou": scores.mean(axis=(0, 2)).tolist(),
        "paired_delta_95pct": np.quantile(draws, (0.025, 0.975)).tolist(),
        "sets_meeting_threshold": (scores >= threshold).sum(axis=(0, 2)).tolist(),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--reference-cache", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roster", type=Path, help="Optional exact asset roster")
    parser.add_argument("--triple-samples", type=int, default=0, choices=range(57))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output filename")
    assets = list(cached_assets(args.dataset, args.split, args.reference_cache))
    if args.roster is not None:
        names = args.roster.read_text().splitlines()
        roster = set(names)
        assets = [(name, path) for name, path in assets if name in roster]
        if len(names) != len(roster) or {name for name, _ in assets} != roster:
            parser.error("roster must list distinct assets from the requested split")
    if not assets:
        parser.error("the requested split is empty")
    for _, cache in assets:
        if not cache.is_file():
            raise FileNotFoundError(f"missing held-out reference cache {cache}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.18)
    models = [
        geometry_modules(path, device) for path in (args.baseline, args.candidate)
    ]
    pairs = list(combinations(range(8), 2))
    singles = [(i,) for i in range(8)]
    triple_sets = list(combinations(range(8), 3))
    triples = [
        triple_sets[int(index)]
        for index in np.random.default_rng(9781).choice(
            len(triple_sets), args.triple_samples, replace=False
        )
    ]
    rows = []
    for name, cache in assets:
        points, inside, count, _, _, (rgb, _, _, cameras) = evaluate.read_reference(
            cache
        )
        probes = torch.as_tensor(points[:count], device=device)
        truth = torch.as_tensor(inside[:count], device=device, dtype=torch.bool)
        images = torch.stack([image_tensor(view) for view in rgb])[None].to(device)
        rows.append(
            {
                "asset": name,
                "angles_degrees": angles_for_pairs(cameras, pairs).tolist(),
                "single_iou": [
                    score_groups(model, images, singles, probes, truth).tolist()
                    for model in models
                ],
                "paired_iou": [
                    score_groups(model, images, pairs, probes, truth).tolist()
                    for model in models
                ],
            }
        )
        if triples:
            rows[-1]["triple_iou"] = [
                score_groups(model, images, triples, probes, truth).tolist()
                for model in models
            ]
        if len(rows) % 10 == 0 or len(rows) == len(assets):
            print(
                json.dumps({"processed": len(rows), "total": len(assets)}), flush=True
            )
    report = summarize(rows)
    count_summary = {
        "1": summarize_counts(rows, "single_iou", 0.70),
        "2": summarize_counts(rows, "paired_iou", 0.90),
    }
    standard_second = np.random.default_rng(114).permutation(8)[:2]
    standard_pair_index = pairs.index(tuple(sorted(standard_second)))
    standard_pair_scores = np.array(
        [np.asarray(row["paired_iou"])[:, standard_pair_index] for row in rows]
    )
    if triples:
        count_summary["3"] = summarize_counts(rows, "triple_iou", 0.90)
    write_json(
        args.output,
        {
            "split": args.split,
            "checkpoints": [str(args.baseline), str(args.candidate)],
            "score": "occupancy field on the same held-out photos and uniform probes",
            "pairs": pairs,
            "triples": triples,
            "summary": report,
            "by_view_count": count_summary,
            "standard_pair": {
                "photo_indices": standard_second.tolist(),
                "mean_angle_degrees": float(
                    np.mean(
                        [row["angles_degrees"][standard_pair_index] for row in rows]
                    )
                ),
                "asset_mean_iou": standard_pair_scores.mean(axis=0).tolist(),
                "meeting_iou_090": (standard_pair_scores >= 0.9).sum(axis=0).tolist(),
            },
            "assets": rows,
        },
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
