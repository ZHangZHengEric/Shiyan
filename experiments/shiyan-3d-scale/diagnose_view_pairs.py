"""Measure two-view geometry across camera separations on independent assets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from evaluate import occupancy_iou
from object_frame import frame_objects
from shape_codec import (
    codec_from_checkpoint,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import image_tensor, render_views


VIEWS = 8


def prepare(job):
    index, row, source, settings = job
    asset = Asset(source)
    points = (
        np.random.default_rng(28104 + index)
        .uniform(-1, 1, (16384, 3))
        .astype(np.float32)
    )
    images, _, _, cameras = render_views(
        asset, np.random.default_rng([38624, int(row["digest"][:8], 16)]), *settings
    )
    return images, cameras[:, 0], points, asset.contains(points)


def separation_degrees(yaw, indices):
    delta = (yaw[indices[1]] - yaw[indices[0]] + np.pi) % (2 * np.pi) - np.pi
    return float(np.rad2deg(abs(delta)))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    settings = (
        manifest["image_size"],
        VIEWS,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    jobs = [
        (index, row, sources[row["digest"]], settings)
        for index, row in enumerate(manifest["assets"])
        if row["split"] == args.split
    ]
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
    codec = codec_from_checkpoint(source).to(device).eval()
    codec.load_state_dict(source["codec"])
    encoder = image_encoder_from_checkpoint(source).to(device).eval()
    encoder.load_state_dict(source["encoder"])
    center, scale = source.get("normalization") or (torch.zeros(1), torch.ones(1))
    center, scale = center.to(device), scale.to(device)
    pairs = [
        (start, (start + step) % VIEWS) for step in range(1, 5) for start in (5, 2)
    ]
    results = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for (_, row, path, _), (rgb, yaw, points, expected) in zip(
            jobs, pool.map(prepare, jobs), strict=True
        ):
            images = torch.stack([image_tensor(image) for image in rgb]).to(device)
            coordinates = torch.from_numpy(points).to(device)
            scores = []
            for size, selections in (
                (1, [(index,) for index in range(VIEWS)]),
                (2, pairs),
            ):
                for start in range(0, len(selections), 2):
                    part = selections[start : start + 2]
                    inputs = images[torch.as_tensor(part, device=device)]
                    present = torch.ones(
                        len(part), size, dtype=torch.bool, device=device
                    )
                    if source.get("object_frame", False):
                        inputs = frame_objects(inputs, present)
                    fields = codec.decode(encoder(inputs, present) * scale + center)
                    predicted = (
                        sample_volume_logits(
                            fields, coordinates[None].expand(len(part), -1, -1)
                        )
                        .cpu()
                        .numpy()
                        > 0
                    )
                    scores.extend(
                        occupancy_iou(inside, expected) for inside in predicted
                    )
            singles, paired = scores[:VIEWS], scores[VIEWS:]
            for indices, iou in zip(pairs, paired, strict=True):
                results.append(
                    {
                        "asset": path.stem,
                        "yaw_span": separation_degrees(yaw, indices),
                        "nominal_offset": (indices[1] - indices[0]) % VIEWS,
                        "pair_iou": iou,
                        "first_iou": singles[indices[0]],
                        "second_iou": singles[indices[1]],
                    }
                )
    summary = []
    for offset in range(1, 5):
        subset = [
            row
            for row in results
            if row["nominal_offset"] == offset and row["pair_iou"] is not None
        ]
        summary.append(
            {
                "nominal_degrees": offset * 45,
                "scored_pairs": len(subset),
                "mean_pair_iou": mean(row["pair_iou"] for row in subset),
                "mean_best_single_iou": mean(
                    max(row["first_iou"] or 0, row["second_iou"] or 0) for row in subset
                ),
                "pairs_meeting_0_9": sum(row["pair_iou"] >= 0.9 for row in subset),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(
            {"split": args.split, "summary": summary, "pairs": results},
            stream,
            indent=2,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
