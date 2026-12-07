"""Audit target identity and test the geometry effect of RGB framing on held-out photos."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

import evaluate
from diagnose_view_spread import cached_assets, geometry_modules
from object_frame import frame_objects, uniform_background_foreground
from prepare_surface_maps import view_rays
from shape_codec import encode_view_prefixes, sample_volume_logits
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, image_tensor, write_json


def audit_reference(job):
    name, source, digest, cache = job
    if file_digest(source) != digest:
        raise ValueError(f"source no longer matches manifest digest for {name}")
    points, truth, count, _, _, (photos, _, dimensions, cameras) = (
        evaluate.read_reference(cache)
    )
    keep = slice(count)
    asset = Asset(source)
    if not np.array_equal(asset.contains(points[keep]), truth[keep]):
        raise ValueError(
            f"independent reference occupancy does not match the current GLB for {name}"
        )
    truth_masks = []
    for dim, camera in zip(dimensions, cameras, strict=True):
        origin, _, rays, pixels = view_rays(dim, camera, photos.shape[1], 64)
        indices = asset.solid.ray.intersects_location(
            np.broadcast_to(origin, rays.shape), rays, multiple_hits=False
        )[1]
        pixel_mask = np.zeros(64**2, dtype=bool)
        pixel_mask[pixels[indices]] = True
        truth_masks.append(pixel_mask.reshape(64, 64))
    return name, photos, points[keep], truth[keep], np.stack(truth_masks)


@torch.inference_mode()
def score(photos, truth_masks, probes, truth, modules, device):
    encoder, codec, center, scale, framed = modules
    if not framed:
        raise ValueError("framing ablation requires a framed RGB checkpoint")
    order = np.random.default_rng(114).permutation(8)
    images = torch.stack([image_tensor(photos[i]) for i in order])[None].to(device)
    masks = torch.as_tensor(truth_masks[order], device=device)
    sized = F.interpolate(
        masks[:, None].float(), size=images.shape[-2:], mode="nearest"
    )[:, 0].bool()
    present = torch.ones(images.shape[:2], device=device, dtype=torch.bool)
    detected, reliable = uniform_background_foreground(images[0])
    downsampled = F.adaptive_avg_pool2d(detected[:, None].float(), 64)[:, 0] >= 0.5
    missed = (masks & ~downsampled).sum(dim=(1, 2))
    actual = masks.sum(dim=(1, 2))
    methods = {
        "baseline": frame_objects(images, present),
        "raw_rgb": images,
        "limited_zoom": frame_objects(images, present, minimum_crop_fraction=0.7),
        "reference_mask": frame_objects(
            images, present, foreground_override=sized[None]
        ),
    }
    xyz = torch.from_numpy(probes)[None].to(device)
    actual_occupied = torch.as_tensor(truth, device=device)
    result = {}
    for label, inputs in methods.items():
        counts = (1, 2, 8)
        latents = encode_view_prefixes(encoder, inputs, counts)
        estimates = {}
        for count, latent in latents.items():
            volume = codec.decode(latent * scale + center)
            predicted = sample_volume_logits(volume, xyz)[0] > 0
            union = (predicted | actual_occupied).sum()
            estimates[str(count)] = float(
                (predicted & actual_occupied).sum() / union.clamp_min(1)
            )
        result[label] = estimates
    return {
        "iou": result,
        "crop_enabled": reliable.tolist(),
        "reference_foreground_pixels": actual.tolist(),
        "missed_foreground_pixels": missed.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-cache", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("use a new output filename and positive workers")
    reference = json.loads(args.reference_report.read_text())
    if (
        reference["view_source"] != "held-out"
        or Path(reference["geometry_checkpoint_path"]).resolve()
        != args.checkpoint.resolve()
    ):
        parser.error("use a held-out report from the same checkpoint")
    expected = {
        row["asset"]: row["results"]
        for row in reference["assets"]
        if row["split"] == args.split
    }
    paths = {
        Path(row["path"]).stem: (Path(row["path"]), row["digest"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    jobs = [
        (name, *paths[name], cache)
        for name, cache in cached_assets(args.dataset, args.split, args.reference_cache)
    ]
    if not jobs or {name for name, *_ in jobs} != expected.keys():
        parser.error("dataset and report assets must match")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.18)
    modules = geometry_modules(args.checkpoint, device)
    results = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for name, photos, probes, truth, masks in pool.map(audit_reference, jobs):
            for record in expected[name]:
                if record["uniform_occupancy"]["reference"] != int(truth.sum()):
                    raise ValueError(f"probe count mismatch for {name}")
            row = {
                "asset": name,
                **score(photos, masks, probes, truth, modules, device),
            }
            results.append(row)
            if len(results) % 10 == 0 or len(results) == len(jobs):
                print(
                    json.dumps({"audited": len(results), "expected": len(jobs)}),
                    flush=True,
                )
    max_delta = max(
        abs(
            row["iou"]["baseline"][str(i)]
            - expected[row["asset"]][i - 1]["uniform_iou"]
        )
        for row in results
        for i in (1, 2, 8)
    )
    summary = {
        variant: {
            count: mean(row["iou"][variant][count] for row in results)
            for count in ("1", "2", "8")
        }
        for variant in results[0]["iou"]
    }
    write_json(
        args.output,
        {
            "assets": len(jobs),
            "reference_sha_and_labels_verified": True,
            "max_baseline_delta": max_delta,
            "summary": summary,
            "rows": results,
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
