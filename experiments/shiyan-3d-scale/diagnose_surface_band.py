"""Measure how much occupancy error can be fixed near the reference surface."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from trimesh.proximity import closest_point

from diagnose_view_pairs import prepare
from diagnose_view_fusion import cached_input, cached_tasks
from evaluate import occupancy_iou
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import image_tensor, write_json


COUNTS = (1, 2, 4, 8)
BANDS = (0.01, 0.025, 0.05, 0.10)


def score_bands(occupied, truth, distance):
    missed, extra = ~occupied & truth, occupied & ~truth
    return {
        "base_iou": occupancy_iou(occupied, truth),
        "missing": int(missed.sum()),
        "extra": int(extra.sum()),
        "bands": {
            str(width): {
                "corrected_iou": occupancy_iou(
                    np.where(distance <= width, truth, occupied), truth
                ),
                "missing_inside_band": int((missed & (distance <= width)).sum()),
                "extra_inside_band": int((extra & (distance <= width)).sum()),
            }
            for width in BANDS
        },
    }


def compare_surface(source, points, truth, predictions):
    mask = (predictions != truth).any(axis=0)
    distance = np.full(len(points), np.inf, dtype=np.float32)
    errors = points[mask]
    if len(errors):
        mesh = Asset(source).solid
        distance[mask] = np.concatenate(
            [
                closest_point(mesh, errors[i : i + 128])[1]
                for i in range(0, len(errors), 128)
            ]
        )
    return {
        "asset": source.stem,
        "occupied_probes": int(truth.sum()),
        "results": {
            str(count): score_bands(occupied, truth, distance)
            for count, occupied in zip(COUNTS, predictions, strict=True)
        },
    }


def summarize(rows):
    summary = {}
    for count in COUNTS:
        values = [row["results"][str(count)] for row in rows]
        missing = sum(row["missing"] for row in values)
        extra = sum(row["extra"] for row in values)
        summary[str(count)] = {
            "mean_iou": mean(row["base_iou"] for row in values),
            "missing": missing,
            "extra": extra,
            "bands": {},
        }
        for width in BANDS:
            key = str(width)
            stats = [row["bands"][key] for row in values]
            summary[str(count)]["bands"][key] = {
                "mean_corrected_iou": mean(row["corrected_iou"] for row in stats),
                "missing_fraction_inside_band": sum(
                    row["missing_inside_band"] for row in stats
                )
                / max(1, missing),
                "extra_fraction_inside_band": sum(
                    row["extra_inside_band"] for row in stats
                )
                / max(1, extra),
            }
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--reference-cache", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error("use a new output and a positive worker count")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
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
        (index, row, sources[row["digest"]], settings)
        for index, row in enumerate(manifest["assets"])
        if row["split"] == args.split
    ]
    if not jobs:
        parser.error("selected split contains no assets")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    codec = codec_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
    center, scale = center.to(device), scale.to(device)
    order = np.random.default_rng(114).permutation(8)
    reader, tasks = prepare, jobs
    if args.reference_cache is not None:
        reader, tasks = cached_input, list(cached_tasks(jobs, args.reference_cache))
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = []
        for (_, _, source, _), (rgb, _, points, truth) in zip(
            jobs, pool.map(reader, tasks), strict=True
        ):
            if not truth.any():
                continue
            images = torch.stack([image_tensor(rgb[i]) for i in order])[None].to(device)
            query = torch.from_numpy(points)[None].to(device)
            predictions = []
            for code in encode_view_prefixes(
                encoder, images, COUNTS, state.get("object_frame", False)
            ).values():
                volume = codec.decode(code * scale + center)
                predictions.append(
                    sample_volume_logits(volume, query)[0].cpu().numpy() > 0
                )
            results.append(
                pool.submit(
                    compare_surface, source, points, truth, np.stack(predictions)
                )
            )
            if len(results) % 25 == 0 or len(results) == len(jobs):
                print(
                    json.dumps({"decoded": len(results), "total": len(jobs)}),
                    flush=True,
                )
        rows = [result.result() for result in results]
    if not rows:
        raise ValueError("no selected asset occupied the sampled probes")
    summary = summarize(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "checkpoint": str(args.checkpoint),
            "split": args.split,
            "summary": summary,
            "assets": rows,
        },
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
