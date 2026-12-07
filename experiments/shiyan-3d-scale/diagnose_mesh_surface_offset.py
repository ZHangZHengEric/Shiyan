"""Measure possible normal-direction shifts of the learned tetrahedral surface."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_exported_geometry import contains_in_batches
from evaluate import reference_uniform_points
from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    sample_mesh_lattice,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint


def offset_curve(lattice, points, expected, offsets):
    intersection = torch.zeros_like(offsets, dtype=torch.long)
    predicted_total = torch.zeros_like(intersection)
    for xyz, truth in zip(
        points.split(32768, dim=1), expected.split(32768), strict=True
    ):
        logits, slopes = sample_mesh_lattice(lattice, xyz, return_slope=True)
        predicted = logits > offsets[:, None] * slopes.clamp_min(25)
        predicted_total += predicted.sum(1)
        intersection += (predicted & truth).sum(1)
    union = predicted_total + expected.sum() - intersection
    return (intersection / union.clamp_min(1)).tolist()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--asset", action="append", required=True)
    parser.add_argument("--probes", type=int, default=524288)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.probes < 1:
        parser.error("use a new output and a positive probe count")

    manifest_path = args.dataset / "manifest.json"
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("fixed_training_examples") != file_digest(manifest_path):
        parser.error("use the matching fixed training dataset")
    manifest = json.loads(manifest_path.read_text())
    preparation = json.loads((args.dataset / "preparation.json").read_text())
    sources = {row["digest"]: Path(row["path"]) for row in preparation["sources"]}
    train = [row for row in manifest["assets"] if row["split"] == "train"]
    available = {sources[row["digest"]].stem for row in train}
    if len(set(args.asset)) != len(args.asset) or not set(args.asset) <= available:
        parser.error("select distinct assets from the fixed training dataset")
    pool = fixed_training_view_pool(manifest)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.25)
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    codec = codec_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    mesh_head = mesh_head_from_checkpoint(state).to(device).eval()
    center, scale = [value.to(device) for value in state["normalization"]]
    resolution = state["mesh_training_resolution"]
    offsets = torch.arange(-8, 9, device=device) * 0.00025
    counts = list(range(1, 9))
    seeds = (4371928, 4130531)
    report = {
        "checkpoint": str(args.checkpoint),
        "offsets": offsets.tolist(),
        "seeds": seeds,
        "probes": args.probes,
        "rows": {},
    }
    for i, row in enumerate(train):
        path = sources[row["digest"]]
        if path.stem not in args.asset:
            continue
        solid = Asset(path).solid
        observations = []
        for seed in seeds:
            points = reference_uniform_points(
                np.random.default_rng([seed, i]), args.probes
            )
            occupied = contains_in_batches(solid, points)
            observations.append(
                (
                    torch.from_numpy(points)[None].to(device),
                    torch.from_numpy(occupied).to(device),
                )
            )
        indices = fixed_training_view_indices(i, pool)
        with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
            images = torch.stack(
                [image_tensor(image) for image in cache["images"][indices]]
            )[None].to(device)
        row_scores = {}
        for count, code in encode_view_prefixes(
            encoder, images, counts, state["object_frame"]
        ).items():
            volume, detail = decode_geometry(codec, code * scale + center)
            bounds = (
                mesh_head.mesh_bounds(volume) if state["mesh_compact_bounds"] else None
            )
            fields = mesh_head.refined_lattice(
                volume, resolution, bounds=bounds, detail=detail
            )
            curves = [
                offset_curve((*fields, bounds), points, labels, offsets)
                for points, labels in observations
            ]
            row_scores[str(count)] = curves
        report["rows"][path.stem] = row_scores
        write_json(args.output, report)
        print(
            json.dumps({"asset": path.stem, "evaluated": len(row_scores)}), flush=True
        )


if __name__ == "__main__":
    main()
